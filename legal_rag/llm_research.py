"""
Advanced LLM Interface for Legal RAG Pipeline
Research-grade implementation with:
- Configurable model selection and parameters
- JSON response validation and recovery
- Comprehensive prompt management
- Dynamic context optimization
- Error handling and retry logic
- Audit logging
"""

import os
import json
import time
from typing import TypedDict, List, Dict, Any, Optional
from datetime import datetime
import re

from openai import OpenAI, APIError, Timeout
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

from config import RAGConfig
from logger_config import setup_logging, ContextualTimer, AuditLogger, MetricsTracker
from rag_research import FAISSRetrieverResearch

load_dotenv()

logger = setup_logging(RAGConfig.LOG_DIR, RAGConfig.LOG_LEVEL)


# ---------------------------------------------------------------------------
# ReAct Query Engineering helpers (module-level, no LLM required)
# ---------------------------------------------------------------------------
_LEGAL_ABBR_MAP = [
    (r'\bIPC\b',      'BNS (Bharatiya Nyaya Sanhita)'),
    (r'\bCrPC\b',     'BNSS (Bharatiya Nagarik Suraksha Sanhita)'),
    (r'\bIEA\b',      'BSA (Bharatiya Sakshya Adhiniyam)'),
    (r'\bIT Act\b',   'Information Technology Act'),
    (r'\bMV Act\b',   'Motor Vehicles Act'),
    (r'\bNDPS\b',     'Narcotics Drugs and Psychotropic Substances Act'),
    (r'\bPOCSO\b',    'Protection of Children from Sexual Offences Act'),
    (r'\bPOSH\b',     'Sexual Harassment of Women at Workplace Act'),
    (r'\bRTI\b',      'Right to Information Act'),
    (r'\bPCA\b',      'Prevention of Corruption Act'),
    (r'\bPMLA\b',     'Prevention of Money Laundering Act'),
]


def _rule_based_query_expand(query: str, feedback: str = "") -> str:
    """
    Expand a legal query using rule-based abbreviation substitution.
    Appends evaluator feedback as a steering hint when provided.
    """
    expanded = query
    for pattern, replacement in _LEGAL_ABBR_MAP:
        expanded = re.sub(pattern, replacement, expanded, flags=re.IGNORECASE)
    if feedback:
        expanded = f"{expanded}\nNote for retrieval: {feedback}"
    return expanded


class State(TypedDict):
    """Pipeline state for the dual-layer RAG workflow."""
    query: str                    # current (possibly refined) query
    original_query: str           # user's original query, never overwritten
    contexts: List[str]
    response: str
    metadata: Optional[Dict[str, Any]]
    # Feedback / evaluation loop state
    eval_attempts: int            # number of evaluate→refine cycles triggered
    dynamic_k: int                # retrieval k; expands +5 on each retry
    quality_pass: bool            # True when Evaluation Agent approved response
    eval_feedback: str            # Evaluation Agent's critique for query engineer


class LLMConfigError(Exception):
    """Configuration error for LLM."""
    pass


class ResponseValidationError(Exception):
    """Response validation error."""
    pass


class LLMInterfaceResearch:
    """
    Research-grade LLM interface with advanced features.
    
    Improvements over original:
    - Configurable model and parameters
    - JSON response validation and recovery
    - Retry logic with exponential backoff
    - Comprehensive error handling
    - Audit logging for all interactions
    - Metrics tracking
    """
    
    def __init__(self,
                 model: str = None,
                 api_key_env: str = None,
                 api_base_url_env: str = None,
                 temperature: float = None,
                 top_p: float = None,
                 max_tokens: int = None,
                 max_retries: int = None,
                 timeout: int = None):
        """
        Initialize LLM interface.
        
        Args:
            model: Model name (uses config default if None)
            api_key_env: Environment variable for API key
            api_base_url_env: Environment variable for API base URL
            temperature: Sampling temperature (0-1)
            top_p: Nucleus sampling parameter
            max_tokens: Maximum tokens in response
            max_retries: Maximum number of retries on failure
            timeout: Request timeout in seconds
        """
        self.config = RAGConfig.get_config()
        
        self.model = model or self.config.get('LLM_MODEL', RAGConfig.LLM_MODEL)
        self.temperature = temperature if temperature is not None else self.config.get('LLM_TEMPERATURE', RAGConfig.LLM_TEMPERATURE)
        self.top_p = top_p if top_p is not None else self.config.get('LLM_TOP_P', RAGConfig.LLM_TOP_P)
        self.max_tokens = max_tokens or self.config.get('LLM_MAX_TOKENS', RAGConfig.LLM_MAX_TOKENS)
        self.max_retries = max_retries or self.config.get('LLM_MAX_RETRIES', RAGConfig.LLM_MAX_RETRIES)
        self.timeout = timeout or self.config.get('LLM_TIMEOUT', RAGConfig.LLM_TIMEOUT)
        
        api_key_env = api_key_env or self.config.get('LLM_API_KEY_ENV', RAGConfig.LLM_API_KEY_ENV)
        api_base_url_env = api_base_url_env or self.config.get('LLM_API_BASE_URL_ENV', RAGConfig.LLM_API_BASE_URL_ENV)
        
        # Get API credentials
        api_key = os.getenv(api_key_env)
        api_base_url = os.getenv(api_base_url_env)

        self.use_local_llm = not bool(api_key)
        self.local_llm_pipe = None  # lazy-loaded on first use

        if api_key:
            # Initialize OpenAI-compatible API client
            self.client = OpenAI(api_key=api_key, base_url=api_base_url, timeout=self.timeout)
            logger.info(f"API LLM ready: {self.model}")
        else:
            self.client = None
            logger.warning(
                f"No {api_key_env} set — google/flan-t5-base will be used for local generation."
            )
        
        # Initialize components
        self.retriever = FAISSRetrieverResearch()
        self.audit_logger = AuditLogger(self.config.get('AUDIT_LOG_DIR', RAGConfig.AUDIT_LOG_DIR))
        self.metrics_tracker = MetricsTracker(self.config.get('METRICS_DIR', RAGConfig.METRICS_DIR))
        
        logger.info(f"Initialized LLMInterfaceResearch",
                   extra={'extra_fields': {
                       'model': self.model,
                       'temperature': self.temperature,
                       'top_p': self.top_p,
                       'max_tokens': self.max_tokens
                   }})
    
    # ------------------------------------------------------------------
    # Local HuggingFace LLM support (TinyLlama-1.1B-Chat)
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_hf_snapshot(model_id: str) -> str:
        """Return the absolute local snapshot directory for a cached HF model.

        Avoids passing the model name string to from_pretrained (which triggers
        a broken HF-hub resolution path in newer transformers under offline mode).
        """
        import os as _os
        # Try common HF cache locations
        hf_cache = (
            _os.environ.get("HF_HUB_CACHE")
            or _os.environ.get("HUGGINGFACE_HUB_CACHE")
            or _os.path.join(_os.path.expanduser("~"), ".cache", "huggingface", "hub")
        )
        cache_key = "models--" + model_id.replace("/", "--")
        model_cache = _os.path.join(hf_cache, cache_key)

        # Follow refs/main pointer when available
        refs_main = _os.path.join(model_cache, "refs", "main")
        if _os.path.exists(refs_main):
            with open(refs_main) as fh:
                snapshot_hash = fh.read().strip()
            candidate = _os.path.join(model_cache, "snapshots", snapshot_hash)
            if _os.path.isdir(candidate):
                return candidate

        # Fall back to the first available snapshot directory
        snapshots_dir = _os.path.join(model_cache, "snapshots")
        if _os.path.isdir(snapshots_dir):
            entries = [
                e for e in _os.listdir(snapshots_dir)
                if _os.path.isdir(_os.path.join(snapshots_dir, e))
            ]
            if entries:
                return _os.path.join(snapshots_dir, entries[0])

        raise FileNotFoundError(
            f"Could not locate cached snapshot for '{model_id}' under {hf_cache}"
        )

    def _load_local_llm(self):
        """Lazy-load google/flan-t5-base for fully offline generation.

        Passes the resolved local snapshot path directly to from_pretrained so
        that transformers never attempts an online HF-hub resolution (which is
        broken in the installed transformers version when local_files_only=True).
        """
        if self.local_llm_pipe is not None:
            return
        try:
            from transformers import (
                AutoTokenizer,
                AutoModelForSeq2SeqLM,
                pipeline as hf_pipeline,
            )
            local_path = self._resolve_hf_snapshot("google/flan-t5-base")
            logger.info(f"Loading flan-t5-base from {local_path} ...")
            tokenizer = AutoTokenizer.from_pretrained(local_path)
            model = AutoModelForSeq2SeqLM.from_pretrained(local_path)
            self.local_llm_pipe = hf_pipeline(
                "text2text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=512,
                do_sample=False,
            )
            logger.info("flan-t5-base loaded successfully.")
        except Exception as exc:
            logger.error(f"Failed to load flan-t5-base: {exc}")
            raise LLMConfigError(f"Cannot load local LLM: {exc}")

    def _call_local_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a response using the local flan-t5-base model.

        flan-t5-base is a seq2seq model that cannot follow complex JSON schemas.
        We use a minimal extractive prompt and wrap the output in a valid JSON
        structure so the rest of the pipeline does not loop on parse failures.
        """
        self._load_local_llm()
        # Minimal prompt flan-t5 can follow — strip the long schema instructions
        simple_prompt = (
            "Indian legal question: "
            + user_prompt[:350]
            + "\nList the applicable Indian laws and sections:"
        )
        with ContextualTimer(logger, "Local flan-t5-base generation"):
            result = self.local_llm_pipe(simple_prompt)
        raw_text = result[0].get("generated_text", "").strip() or "Unable to determine"
        # Return valid JSON so _validate_json_response can parse it immediately
        return json.dumps({
            "charges": [{"law": raw_text, "section": "See text"}],
            "note": (
                "Generated by local google/flan-t5-base (limited quality). "
                "Set OPENAI_API_KEY for full legal analysis."
            ),
            "model": "google/flan-t5-base"
        })

    # ------------------------------------------------------------------

    def _generate_system_prompt(self) -> str:
        """Generate system prompt from config."""
        return self.config.get('SYSTEM_PROMPT', RAGConfig.SYSTEM_PROMPT)
    
    def _generate_user_prompt(self, query: str, contexts: List[str]) -> str:
        """Generate user prompt with contexts."""
        prompt = f"""
TASK:
Analyze the given complaint and provided contexts.
Use ONLY the contexts and valid legal sources — never hallucinate or assume laws/sections not supported by contexts.
Select ONLY relevant laws/sections based on the complaint's domain (e.g., criminal, civil, consumer, cyber, family, labor, constitutional violations like fundamental rights, or hybrid). Omit any laws/sections that are completely irrelevant or not applicable.
Do NOT invent Act names or Section numbers that are NOT present in the contexts or in the local statute index.
If the context is insufficient or irrelevant for any aspect, explicitly state in the note: "Insufficient context for [specific aspect, e.g., constitutional violation]."

INPUT COMPLAINT:
{query}

CONTEXTS (for reference only, do not invent beyond these):
{chr(10).join(contexts)}

OUTPUT FORMAT:
Respond ONLY in valid JSON.
Include fields ONLY if applicable. Omit irrelevant fields (e.g., bailable/cognizable/max_imprisonment/penalty for non-criminal laws; applicability if obvious or not applicable; omit 'charges' entirely if no charges apply).

{{
    "victim": "Identified victim, if any",
    "culprit": "Identified culprit, if any",
    "charges": [
        {{
            "law": "Act + Section/Article (e.g., BNS Sec. 115 or Constitution Article 21 or IT Act etc)",
            "description": "Brief description of the offence/violation",
            "bailable": "Yes/No (omit if not criminal)",
            "cognizable": "Yes/No (omit if not criminal)",
            "max_imprisonment": "e.g., Up to 3 years (omit if not applicable)",
            "penalty": "Fine (if mentioned, e.g., Up to Rs. 10,000; omit if not applicable)",
            "applicability": "Individual / Group / Company (omit if obvious or not applicable)"
        }}
    ],
    "note": "Clarifications, limitations, or insufficiency message (e.g., insufficient context, BNSS procedure for FIR if criminal)"
}}

RULES:
- Avoid outdated laws (e.g., IPC/CrPC/IEA). Use ONLY current equivalents (e.g., BNS/BNSS/BSA/IT Act or similar based on contexts).
- If a law/section is unclear or not supported in context, omit it entirely → do not guess or mark it as anything.
- Handle hybrid domains by listing all applicable laws without duplication.
- Do not add unnecessary text outside JSON.
- Prefer brevity, clarity, and correctness.
- In 'note', mention procedures (e.g., BNSS for FIR, tribunal referral) if relevant, but avoid repeating charges. If no charges apply, provide guidance on next steps (e.g., civil suit, consumer forum).
- For non-criminal domains (e.g., civil, labor, taxation), omit criminal-specific fields like bailable/cognizable, and focus on relevant remedies or procedures.
"""
        return prompt
    
    def _validate_json_response(self, response_text: str) -> Dict[str, Any]:
        """
        Validate and parse JSON response from LLM.
        
        Handles:
        - Extracting JSON from text with markdown code blocks
        - Recovering from minor JSON formatting issues
        - Comprehensive error reporting
        
        Args:
            response_text: Raw response from LLM
        
        Returns:
            Parsed JSON as dictionary
        
        Raises:
            ResponseValidationError: If JSON is invalid and cannot be recovered
        """
        # Try direct parsing first
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            pass
        
        # Try extracting JSON from markdown code blocks
        json_patterns = [
            r'```json\s*(.*?)\s*```',
            r'```\s*(.*?)\s*```',
        ]

        for pattern in json_patterns:
            matches = re.findall(pattern, response_text, re.DOTALL)
            for match in matches:
                try:
                    return json.loads(match)
                except json.JSONDecodeError:
                    continue

        # Brace-counting extraction: find the outermost {...} block
        start = response_text.find('{')
        if start != -1:
            depth = 0
            for i, ch in enumerate(response_text[start:], start):
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        candidate = response_text[start:i + 1]
                        try:
                            return json.loads(candidate)
                        except json.JSONDecodeError:
                            # Try removing trailing commas
                            try:
                                cleaned = re.sub(r',\s*([}\]])', r'\1', candidate)
                                return json.loads(cleaned)
                            except json.JSONDecodeError:
                                pass
                        break
        
        logger.error(f"Failed to parse JSON response: {response_text[:200]}...")
        raise ResponseValidationError(f"Invalid JSON response from LLM")
    
    def _call_llm_with_retry(self, system_prompt: str, user_prompt: str) -> str:
        """
        Call LLM with retry logic and exponential backoff.
        Falls back to local TinyLlama when the API client is absent or all retries fail.
        """
        # ── No API client: go straight to local LLM ───────────────────────
        if self.client is None:
            logger.info("No API client configured — using local TinyLlama.")
            return self._call_local_llm(system_prompt, user_prompt)

        backoff_multiplier = self.config.get('LLM_RETRY_BACKOFF', RAGConfig.LLM_RETRY_BACKOFF)
        last_error = None

        for attempt in range(self.max_retries):
            try:
                with ContextualTimer(logger, f"LLM API call (attempt {attempt + 1}/{self.max_retries})"):
                    completion = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        temperature=self.temperature,
                        top_p=self.top_p,
                        max_tokens=self.max_tokens,
                    )

                response_text = completion.choices[0].message.content
                logger.debug(f"LLM API response received ({len(response_text)} chars)")
                return response_text

            except (APIError, Timeout) as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    wait_time = backoff_multiplier ** attempt
                    logger.warning(
                        f"API call failed (attempt {attempt + 1}), retrying in {wait_time}s: {e}"
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(f"All API attempts failed: {e}. Falling back to local LLM.")

        # ── All API retries exhausted: fall back to local TinyLlama ────────
        try:
            return self._call_local_llm(system_prompt, user_prompt)
        except LLMConfigError:
            raise last_error  # re-raise original API error if local also unavailable
    
    def retrieve_node(self, state: State) -> State:
        """
        RAG retrieval node: Get contexts for query.
        
        Args:
            state: Pipeline state
        
        Returns:
            Updated state with contexts
        """
        query = state["query"]
        
        with ContextualTimer(logger, "Retrieval stage"):
            retrieval_start = time.time()
            effective_k = state.get("dynamic_k") or RAGConfig.FINAL_RETRIEVE_K
            # Prefer hybrid (BM25 + dense) retrieval when available
            if hasattr(self.retriever, 'hybrid_retrieve'):
                results = self.retriever.hybrid_retrieve(query, k=effective_k)
            else:
                results = self.retriever.retrieve(query, k=effective_k)
            retrieval_time = time.time() - retrieval_start
        
        # Extract context strings
        contexts = []
        for result in results:
            metadata = result['metadata']
            source_info = f"[{metadata.get('act_name', 'Unknown')} - "
            if metadata.get('section_number'):
                source_info += f"{metadata.get('section_number')} - "
            source_info += f"Page {metadata.get('page_number', '?')}]"
            
            contexts.append(f"{source_info}\n{result['content']}")
        
        state["contexts"] = contexts
        
        # Track metrics
        if not state.get("metadata"):
            state["metadata"] = {}
        state["metadata"]["retrieval_time"] = retrieval_time
        state["metadata"]["contexts_retrieved"] = len(contexts)
        
        logger.info(f"Retrieval complete: {len(contexts)} contexts retrieved")
        
        return state
    
    def generate_node(self, state: State) -> State:
        """
        LLM generation node: Generate legal analysis based on contexts.
        
        Args:
            state: Pipeline state
        
        Returns:
            Updated state with LLM response
        """
        query = state["query"]
        contexts = state.get("contexts", [])
        
        if not contexts:
            logger.warning("No contexts available for generation")
            state["response"] = json.dumps({
                "error": "No relevant legal information found in knowledge base",
                "note": "Insufficient context to provide legal analysis"
            })
            return state
        
        # Ensure metadata is initialized
        if not state.get("metadata"):
            state["metadata"] = {}

        # Generate prompts
        system_prompt = self._generate_system_prompt()
        user_prompt = self._generate_user_prompt(query, contexts)
        
        try:
            # Call LLM with retry logic
            with ContextualTimer(logger, "LLM generation"):
                llm_start = time.time()
                response_text = self._call_llm_with_retry(system_prompt, user_prompt)
                llm_time = time.time() - llm_start
            
            # Validate and parse JSON
            if self.config.get('VALIDATE_JSON_OUTPUT', RAGConfig.VALIDATE_JSON_OUTPUT):
                try:
                    parsed_response = self._validate_json_response(response_text)
                    state["response"] = json.dumps(parsed_response, indent=2)
                except ResponseValidationError as e:
                    logger.error(f"JSON validation failed: {str(e)}")
                    state["response"] = json.dumps({
                        "error": "Response validation failed",
                        "raw_response": response_text[:500],
                        "note": "The LLM response could not be parsed. Please review raw response."
                    })
            else:
                state["response"] = response_text
            
            # Track metrics
            state["metadata"]["llm_time"] = llm_time
            state["metadata"]["response_length"] = len(state["response"])
            
            logger.info(f"Generation complete ({llm_time:.2f}s)")
        
        except Exception as e:
            logger.error(f"Generation failed: {str(e)}", exc_info=True)
            state["response"] = json.dumps({
                "error": f"Generation failed: {str(e)}",
                "note": "An error occurred while generating the legal analysis"
            })
        
        return state
    
    def _llm_query_engineer(self, original_query: str, feedback: str, prev_response: str) -> str:
        """
        Use the LLM itself to reformulate the query based on the evaluator's critique.
        Falls back to rule-based expansion when the API is unavailable.
        """
        prompt = (
            "You are a legal query engineer specialising in Indian law retrieval.\n"
            "Reformulate the query below so it retrieves more relevant documents from a FAISS "
            "index of Indian legal statutes.\n\n"
            f"Original query: {original_query}\n"
            f"Previous response (inadequate):\n{prev_response[:300]}\n"
            f"Evaluator critique: {feedback}\n\n"
            "Output ONLY the reformulated query text, nothing else."
        )
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200,
            )
            return completion.choices[0].message.content.strip()
        except Exception as exc:
            logger.warning(f"LLM query engineering failed, using rule-based fallback: {exc}")
            return _rule_based_query_expand(original_query, feedback)

    def query_engineer_node(self, state: State) -> State:
        """
        ReAct Agent — Query Engineering node.

        First pass (eval_attempts == 0):
          Normalises abbreviations and expands the raw user query.
        Retry passes (eval_attempts > 0):
          Uses LLM (or rule-based fallback) to reformulate the query using
          the Evaluation Agent's feedback, steering retrieval toward missing laws.
        """
        query = state["query"]
        original = state.get("original_query") or query
        feedback = state.get("eval_feedback", "")
        eval_attempts = state.get("eval_attempts", 0)
        current_k = state.get("dynamic_k") or RAGConfig.FINAL_RETRIEVE_K

        if eval_attempts == 0:
            # First pass: rule-based expansion only
            refined = _rule_based_query_expand(query)
            logger.info(f"Query Engineer [initial]: '{query[:60]}' → '{refined[:80]}'")
        else:
            # Retry: LLM-based reformulation (with rule-based fallback)
            if self.client is not None and feedback:
                refined = self._llm_query_engineer(original, feedback, state.get("response", ""))
            else:
                refined = _rule_based_query_expand(original, feedback)
            logger.info(f"Query Engineer [retry {eval_attempts}]: reformulated from evaluator feedback")

        new_state = dict(state)
        new_state["query"] = refined
        new_state["original_query"] = original
        # Expand k on retries to cast a wider net
        new_state["dynamic_k"] = current_k + (5 if eval_attempts > 0 else 0)
        new_state["contexts"] = []   # clear stale contexts so retrieve_node fetches fresh
        return new_state

    def evaluate_node(self, state: State) -> State:
        """
        Evaluation Agent (Content Evaluator).

        Two-tier evaluation:
        1. Structural check (always): valid JSON, non-empty charges, no error key.
        2. LLM semantic check (when API available): "Does the response adequately
           address the complaint?" — generates actionable feedback for the query engineer.

        Retry policy: max 2 evaluate→refine cycles (eval_attempts 0 → 1 → 2).
        On the 3rd failure the response is returned as-is with quality_pass=False.
        """
        response = state.get("response", "")
        original = state.get("original_query") or state["query"]
        eval_attempts = state.get("eval_attempts", 0)

        # ── Structural check ───────────────────────────────────────────────
        quality_pass = False
        critique = ""
        try:
            parsed = json.loads(response)
            has_charges = isinstance(parsed.get("charges"), list) and len(parsed["charges"]) > 0
            no_error = "error" not in parsed
            sufficient_length = len(response) > 150
            quality_pass = has_charges and no_error and sufficient_length
            if not quality_pass:
                if not has_charges:
                    critique = ("Response missing applicable charges. "
                                "Broaden query to cover more legal provisions.")
                elif not sufficient_length:
                    critique = "Response too brief. Seek more specific statutory provisions."
        except (json.JSONDecodeError, ValueError):
            critique = "Response is not valid JSON. Simplify the query and retry."

        # ── LLM semantic evaluation (only if structural check passed) ──────
        if quality_pass and self.client is not None:
            eval_prompt = (
                "You are a senior Indian legal reviewer. Evaluate whether the JSON "
                "legal analysis below adequately addresses the complaint.\n\n"
                f"COMPLAINT: {original[:400]}\n\n"
                f"RESPONSE: {response[:700]}\n\n"
                "Answer with EXACTLY one of:\n"
                "PASS — response correctly identifies applicable Indian laws and sections\n"
                "FAIL: <one-sentence reason> — response is incomplete or incorrect\n\n"
                "Your answer:"
            )
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": eval_prompt}],
                    temperature=0.0,
                    max_tokens=100,
                )
                verdict = completion.choices[0].message.content.strip()
                if verdict.upper().startswith("PASS"):
                    quality_pass = True
                    critique = ""
                else:
                    quality_pass = False
                    critique = verdict.replace("FAIL:", "").strip() or "Response incomplete."
                logger.info(f"Evaluation Agent LLM verdict: {verdict[:80]}")
            except Exception as exc:
                logger.warning(f"LLM evaluation failed, using structural result: {exc}")

        # ── Routing decision ───────────────────────────────────────────────
        retry_available = not quality_pass and eval_attempts < 2

        new_state = dict(state)
        new_state["quality_pass"] = quality_pass
        new_state["eval_feedback"] = critique
        # Signal whether retries are exhausted so _route_after_evaluate can stop
        new_state["eval_exhausted"] = not retry_available
        if retry_available:
            new_state["eval_attempts"] = eval_attempts + 1

        if not new_state.get("metadata"):
            new_state["metadata"] = {}
        new_state["metadata"]["quality_pass"] = quality_pass
        new_state["metadata"]["eval_attempts"] = new_state["eval_attempts"]
        new_state["metadata"]["eval_feedback"] = critique

        if retry_available:
            logger.info(
                f"Evaluation Agent: FAIL — scheduling retry "
                f"{new_state['eval_attempts']}/2 | critique: {critique[:80]}"
            )
        else:
            status = "PASS" if quality_pass else "FAIL (max retries reached)"
            logger.info(f"Evaluation Agent: {status}")

        return new_state

    @staticmethod
    def _route_after_evaluate(state: State) -> str:
        """Conditional edge: loop back to query engineer when a retry is pending.

        Routes to END when:
          - quality passed, OR
          - retries are exhausted (eval_exhausted=True set by evaluate_node), OR
          - this is the initial evaluation pass (eval_attempts == 0)
        """
        if state.get("quality_pass"):
            return END
        if state.get("eval_exhausted", False):
            return END
        current_attempts = state.get("metadata", {}).get(
            "eval_attempts", state.get("eval_attempts", 0)
        )
        if current_attempts > 0:
            return "query_engineer"
        return END

    def _initialize_pipeline(self):
        """
        Build the LangGraph pipeline implementing the dual-layer architecture:

        query_engineer → retrieve → generate → evaluate
               ↑                                   │
               └──────────── (retry, max 2) ────────┘
                                                   ↓
                                                  END
        """
        graph = StateGraph(state_schema=State)
        graph.add_node("query_engineer", self.query_engineer_node)
        graph.add_node("retrieve", self.retrieve_node)
        graph.add_node("generate", self.generate_node)
        graph.add_node("evaluate", self.evaluate_node)

        graph.add_edge("query_engineer", "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", "evaluate")
        graph.add_conditional_edges(
            "evaluate",
            self._route_after_evaluate,
            {"query_engineer": "query_engineer", END: END},
        )
        graph.set_entry_point("query_engineer")

        self.app = graph.compile()
        logger.info(
            "Pipeline initialised: query_engineer → retrieve → generate → evaluate "
            "(max 2 feedback loops)"
        )
    
    def process_query(self, query: str) -> str:
        """
        Process legal complaint through RAG pipeline.
        
        Args:
            query: Legal complaint text
        
        Returns:
            JSON string with legal analysis
        """
        if not query or not query.strip():
            return json.dumps({
                "error": "Empty query provided",
                "note": "Please provide a legal complaint or question to analyze."
            })

        if not hasattr(self, 'app'):
            self._initialize_pipeline()
        
        pipeline_start = time.time()
        
        try:
            logger.info(f"Processing query: {query[:100]}...")
            
            # Run pipeline
            result = self.app.invoke({
                "query": query,
                "original_query": query,
                "contexts": [],
                "response": "",
                "metadata": {},
                "eval_attempts": 0,
                "dynamic_k": RAGConfig.FINAL_RETRIEVE_K,
                "quality_pass": False,
                "eval_feedback": "",
            })
            
            pipeline_time = time.time() - pipeline_start
            
            # Track metrics
            self.metrics_tracker.record_pipeline(
                total_time=pipeline_time,
                retrieval_time=result["metadata"].get("retrieval_time", 0),
                llm_time=result["metadata"].get("llm_time", 0),
                contexts_used=result["metadata"].get("contexts_retrieved", 0),
                success=True
            )
            
            # Audit log
            if self.config.get('SAVE_AUDIT_LOG', RAGConfig.SAVE_AUDIT_LOG):
                self.audit_logger.log_query_response(
                    query,
                    result["contexts"],
                    result["response"],
                    result["metadata"]
                )
            
            logger.info(f"Query processing complete ({pipeline_time:.2f}s)")
            
            return result["response"]
        
        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
            
            pipeline_time = time.time() - pipeline_start
            self.metrics_tracker.record_pipeline(
                total_time=pipeline_time,
                retrieval_time=0,
                llm_time=0,
                contexts_used=0,
                success=False,
                error=str(e)
            )
            
            raise


# Global LLM instance (lazy loaded)
_llm_instance = None


def get_llm_interface() -> LLMInterfaceResearch:
    """Get or create global LLM interface instance."""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LLMInterfaceResearch()
    return _llm_instance


def process_query(query: str) -> str:
    """
    Process legal complaint through RAG pipeline.
    Convenience function matching original API.
    
    Args:
        query: Legal complaint text
    
    Returns:
        JSON string with legal analysis
    """
    llm = get_llm_interface()
    return llm.process_query(query)


if __name__ == "__main__":
    """
    Test LLM interface.
    """
    try:
        llm = LLMInterfaceResearch()
        
        # Test query
        test_query = "I was stolen from in a shop. What are my legal options?"
        
        print(f"Processing query: {test_query}")
        print("="*60)
        
        response = llm.process_query(test_query)
        
        print("Response:")
        print(response)
    
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
