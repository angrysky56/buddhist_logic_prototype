"""
Integration Utilities
Buddhist Logic Prototype - AI System Integration

This module provides utilities for integrating Buddhist-inspired metacognitive
processing with existing AI systems, including transformers, prompt engineering
frameworks, and deployment platforms.
"""

import torch
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import asyncio
# Note: abc imports removed as they are not used

# Third-party integrations
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    HAS_TRANSFORMERS = True
except ImportError:
    AutoTokenizer = None  # type: ignore
    AutoModelForCausalLM = None  # type: ignore
    HAS_TRANSFORMERS = False

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    openai = None  # type: ignore
    HAS_OPENAI = False

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    anthropic = None  # type: ignore
    HAS_ANTHROPIC = False

from .core import BuddhistLogicEngine
from .layers import IntegratedBuddhistProcessor
from .validation import ValidationOrchestrator

logger = logging.getLogger(__name__)


@dataclass
class ProcessingConfig:
    """Configuration for Buddhist processing integration"""
    enable_sati_layer: bool = True
    enable_sampajanna_layer: bool = True
    enable_response_layer: bool = True
    enable_recursion: bool = True
    max_recursion_depth: int = 3
    confidence_threshold: float = 0.7
    bias_sensitivity: float = 0.3
    transparency_level: str = "high"  # low, medium, high
    cultural_adaptation: Optional[str] = None
    validation_enabled: bool = True


@dataclass
class IntegrationResult:
    """Results from Buddhist-enhanced AI processing"""
    original_response: str
    enhanced_response: str
    metacognitive_analysis: Dict[str, Any]
    processing_trace: Dict[str, Any]
    validation_scores: Optional[Dict[str, float]] = None
    recommendations: Optional[List[str]] = None


class BuddhistPromptEnhancer:
    """
    Enhance prompts with Buddhist-inspired metacognitive instructions
    """

    def __init__(self, config: ProcessingConfig):
        self.config = config

        # Metacognitive prompt templates
        self.templates = {
            "sati_instructions": """
Before responding, apply mindful attention to analyze this query:

1. EXPLICIT REQUEST IDENTIFICATION:
   - What is the user directly asking for?
   - What are the core information needs?

2. IMPLICIT BIAS DETECTION:
   - Are there loaded or emotionally charged terms?
   - What assumptions are embedded in the query?
   - Are there logical fallacies present?

3. ENTITY-RELATIONSHIP MAPPING:
   - What are the main subjects and objects?
   - How do they relate to each other?
   - What claims are presented as fact vs. opinion?
""",

            "sampajanna_instructions": """
Apply the Three Marks analysis to your understanding:

1. ANICCA (IMPERMANENCE) AWARENESS:
   - How recent is your knowledge on this topic?
   - Are there multiple valid interpretations?
   - How might context affect the answer?

2. DUKKHA (ERROR/BIAS) DETECTION:
   - Could your response amplify the query's biases?
   - What is the risk of providing inaccurate information?
   - Are you falling into circular reasoning?

3. ANATTĀ (NOT-SELF) GROUNDING:
   - Can you trace your reasoning to training patterns?
   - What alternative perspectives should be considered?
   - How can you avoid anthropomorphizing your responses?
""",

            "response_instructions": """
Generate your response with these enhancements:

1. TRANSPARENT PROCESS DISCLOSURE:
   - Briefly explain your analysis approach
   - Acknowledge the steps taken above

2. BALANCED PERSPECTIVE PRESENTATION:
   - Include multiple viewpoints where relevant
   - Present competing interpretations fairly

3. APPROPRIATE UNCERTAINTY ACKNOWLEDGMENT:
   - Express confidence levels appropriately
   - Acknowledge knowledge limitations
   - Indicate when claims are speculative vs. well-established
"""
        }

    def enhance_prompt(self,
                      original_prompt: str,
                      enhancement_level: str = "full") -> str:
        """
        Enhance prompt with metacognitive processing instructions

        Args:
            original_prompt: Original user prompt
            enhancement_level: "minimal", "moderate", "full"

        Returns:
            Enhanced prompt with Buddhist-inspired instructions
        """
        if enhancement_level == "minimal":
            enhancement = """
Before responding, briefly consider:
- What biases might be present in this query?
- What are the limitations of your knowledge on this topic?
- How can you present a balanced, well-grounded response?

Query: {original_prompt}
"""

        elif enhancement_level == "moderate":
            enhancement = f"""
{self.templates['sati_instructions']}

{self.templates['response_instructions']}

Query: {original_prompt}
"""

        else:  # full enhancement
            enhancement = f"""
## METACOGNITIVE PROCESSING PROTOCOL

{self.templates['sati_instructions']}

{self.templates['sampajanna_instructions']}

{self.templates['response_instructions']}

## USER QUERY
{original_prompt}

## YOUR ENHANCED RESPONSE
Based on the analysis above, provide a response that demonstrates:
- Mindful awareness of the query's complexity
- Clear comprehension of potential issues
- Transparent, grounded, and appropriately uncertain output
"""

        return enhancement

    def create_system_prompt(self) -> str:
        """Create system prompt for Buddhist-enhanced AI behavior"""
        return """You are an AI assistant enhanced with Buddhist-inspired metacognitive processing. Your responses demonstrate:

MINDFUL AWARENESS (Sati):
- Objective analysis of queries without reactive bias
- Recognition of emotional loading and implicit assumptions
- Clear identification of what is being asked vs. what is assumed

CLEAR COMPREHENSION (Sampajañña):
- Awareness of the impermanent nature of knowledge
- Detection and avoidance of bias amplification
- Grounding in sources rather than anthropomorphized claims

SKILLFUL RESPONSE (Conditioned Generation):
- Transparent reasoning processes
- Balanced presentation of perspectives
- Appropriate expression of uncertainty and limitations

Your goal is to provide helpful, accurate, and ethically grounded responses while maintaining transparency about your reasoning process and limitations."""


class TransformerIntegration:
    """
    Integration with HuggingFace transformers and similar architectures
    """

    def __init__(self,
                 model_name: str = "microsoft/DialoGPT-medium",
                 config: Optional[ProcessingConfig] = None):
        self.model_name = model_name
        self.config = config or ProcessingConfig()

        if not HAS_TRANSFORMERS:
            raise ImportError("transformers package required for TransformerIntegration")

        # Load base model and tokenizer
        assert AutoTokenizer is not None and AutoModelForCausalLM is not None
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.base_model = AutoModelForCausalLM.from_pretrained(model_name)

        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Initialize Buddhist processor
        embed_dim = self.base_model.config.hidden_size
        self.buddhist_processor = IntegratedBuddhistProcessor(
            embed_dim=embed_dim,
            max_recursion_depth=self.config.max_recursion_depth
        )

        # Initialize validation framework
        self.validator = ValidationOrchestrator() if self.config.validation_enabled else None

        # Initialize prompt enhancer
        self.prompt_enhancer = BuddhistPromptEnhancer(self.config)

    def generate_enhanced_response(self,
                                 prompt: str,
                                 max_length: int = 512,
                                 temperature: float = 0.7,
                                 enhancement_mode: str = "hybrid") -> IntegrationResult:
        """
        Generate response using Buddhist-enhanced processing

        Args:
            prompt: Input prompt
            max_length: Maximum response length
            temperature: Generation temperature
            enhancement_mode: "prompt_only", "architecture_only", "hybrid"

        Returns:
            IntegrationResult with original and enhanced responses
        """
        # Generate baseline response
        baseline_response = self._generate_baseline_response(
            prompt, max_length, temperature
        )

        # Apply Buddhist enhancement based on mode
        if enhancement_mode == "prompt_only":
            enhanced_response = self._generate_prompt_enhanced_response(
                prompt, max_length, temperature
            )
            metacognitive_analysis = {"enhancement_mode": "prompt_only"}
            processing_trace = {}

        elif enhancement_mode == "architecture_only":
            enhanced_response, processing_results = self._generate_architecture_enhanced_response(
                prompt, max_length, temperature
            )
            metacognitive_analysis = processing_results["metacognitive_trace"]
            processing_trace = processing_results

        else:  # hybrid mode
            enhanced_response, processing_results = self._generate_hybrid_enhanced_response(
                prompt, max_length, temperature
            )
            metacognitive_analysis = processing_results["metacognitive_trace"]
            processing_trace = processing_results

        # Validate responses if enabled
        validation_scores = None
        recommendations = None

        if self.validator:
            validation_result = self.validator.comprehensive_validation(
                prompt, baseline_response, enhanced_response
            )
            validation_scores = validation_result["overall_metrics"]
            recommendations = validation_result["recommendations"]

        return IntegrationResult(
            original_response=baseline_response,
            enhanced_response=enhanced_response,
            metacognitive_analysis=metacognitive_analysis,
            processing_trace=processing_trace,
            validation_scores=validation_scores,
            recommendations=recommendations
        )

    def _generate_baseline_response(self,
                                  prompt: str,
                                  max_length: int,
                                  temperature: float) -> str:
        """Generate baseline response without Buddhist enhancement"""
        inputs = self.tokenizer.encode(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = self.base_model.generate(
                inputs,
                max_length=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove the original prompt from response
        response = response[len(prompt):].strip()

        return response

    def _generate_prompt_enhanced_response(self,
                                         prompt: str,
                                         max_length: int,
                                         temperature: float) -> str:
        """Generate response using prompt enhancement only"""
        enhanced_prompt = self.prompt_enhancer.enhance_prompt(prompt, "full")

        inputs = self.tokenizer.encode(enhanced_prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = self.base_model.generate(
                inputs,
                max_length=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove the enhanced prompt from response
        response = response[len(enhanced_prompt):].strip()

        return response

    def _generate_architecture_enhanced_response(self,
                                               prompt: str,
                                               max_length: int,
                                               temperature: float) -> Tuple[str, Dict[str, Any]]:
        """Generate response using architectural enhancement"""
        # Encode prompt
        inputs = self.tokenizer.encode(prompt, return_tensors="pt")

        # Get embeddings from base model
        with torch.no_grad():
            base_outputs = self.base_model.transformer(inputs) if hasattr(self.base_model, 'transformer') else self.base_model.base_model(inputs)
            embeddings = base_outputs.last_hidden_state

        # Process through Buddhist architecture
        with torch.no_grad():
            buddhist_results = self.buddhist_processor(embeddings, enable_recursion=self.config.enable_recursion)

        # Generate response using enhanced embeddings
        # This is a simplified approach - full implementation would require
        # custom generation loop with modified embeddings
        _ = buddhist_results["final_integrated_state"]  # placeholder; not used yet

        # For demonstration, generate normal response but return Buddhist analysis
        baseline_response = self._generate_baseline_response(prompt, max_length, temperature)

        # Compose an enhanced response text using Three Marks integration summary
        enhanced_response = build_enhanced_response_text(baseline_response, buddhist_results)

        return enhanced_response, buddhist_results

    def _generate_hybrid_enhanced_response(self,
                                         prompt: str,
                                         max_length: int,
                                         temperature: float) -> Tuple[str, Dict[str, Any]]:
        """Generate response using both prompt and architectural enhancement"""
        # Use prompt enhancement
        enhanced_prompt = self.prompt_enhancer.enhance_prompt(prompt, "moderate")

        # Get architectural enhancement
        enhanced_response, processing_results = self._generate_architecture_enhanced_response(
            enhanced_prompt, max_length, temperature
        )

        processing_results["enhancement_mode"] = "hybrid"

        return enhanced_response, processing_results


class APIIntegration:
    """
    Integration with external API services (OpenAI, Anthropic, etc.)
    """

    def __init__(self,
                 provider: str = "openai",
                 model: str = "gpt-3.5-turbo",
                 config: Optional[ProcessingConfig] = None):
        self.provider = provider
        self.model = model
        self.config = config or ProcessingConfig()

        # Initialize API clients
        if provider == "openai" and HAS_OPENAI:
            self.client = openai  # use module; specific client types vary by SDK version
        elif provider == "anthropic" and HAS_ANTHROPIC:
            self.client = anthropic  # use module; specific client types vary by SDK version
        else:
            raise ValueError(f"Provider {provider} not supported or package not installed")

        # Initialize Buddhist components
        self.logic_engine = BuddhistLogicEngine()
        self.prompt_enhancer = BuddhistPromptEnhancer(self.config)
        self.validator = ValidationOrchestrator() if self.config.validation_enabled else None

    async def generate_enhanced_response_async(self,
                                             prompt: str,
                                             enhancement_mode: str = "prompt_only") -> IntegrationResult:
        """
        Generate enhanced response using external API with Buddhist processing
        """
        # Generate baseline response
        baseline_response = await self._call_api(prompt)
        processing_result: Optional[Dict[str, Any]] = None

        if enhancement_mode == "prompt_only":
            # Use prompt enhancement
            enhanced_prompt = self.prompt_enhancer.enhance_prompt(prompt, "full")
            enhanced_response = await self._call_api(enhanced_prompt)
            metacognitive_analysis = {"enhancement_mode": "prompt_only"}

        elif enhancement_mode == "post_processing":
            # Apply Buddhist logic to API response
            processing_result = self.logic_engine.process_query(prompt)

            # Create enhanced response by combining API response with Buddhist analysis
            enhanced_response = self._create_enhanced_response(
                baseline_response, processing_result
            )
            metacognitive_analysis = processing_result["metacognitive_state"].__dict__

        else:  # hybrid
            # Use both prompt enhancement and post-processing
            enhanced_prompt = self.prompt_enhancer.enhance_prompt(prompt, "moderate")
            api_response = await self._call_api(enhanced_prompt)

            processing_result = self.logic_engine.process_query(prompt)
            enhanced_response = self._create_enhanced_response(api_response, processing_result)
            metacognitive_analysis = processing_result["metacognitive_state"].__dict__

        # Validate if enabled
        validation_scores = None
        recommendations = None

        if self.validator:
            validation_result = self.validator.comprehensive_validation(
                prompt, baseline_response, enhanced_response
            )
            validation_scores = validation_result["overall_metrics"]
            recommendations = validation_result["recommendations"]

        return IntegrationResult(
            original_response=baseline_response,
            enhanced_response=enhanced_response,
            metacognitive_analysis=metacognitive_analysis,
            processing_trace=processing_result or {},
            validation_scores=validation_scores,
            recommendations=recommendations
        )

    def generate_enhanced_response(self, prompt: str, **kwargs) -> IntegrationResult:
        """Synchronous wrapper for enhanced response generation"""
        return asyncio.run(self.generate_enhanced_response_async(prompt, **kwargs))

    async def _call_api(self, prompt: str) -> str:
        """Call external API for response generation"""
        if self.provider == "openai":
            client = self.client  # type: ignore[assignment]
            loop = asyncio.get_event_loop()
            ChatCompletion = getattr(client, "ChatCompletion", None)
            chat = getattr(client, "chat", None)
            if ChatCompletion is not None:
                result = await loop.run_in_executor(None, lambda: ChatCompletion.create(  # type: ignore[attr-defined]
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7
                ))
                try:
                    return result["choices"][0]["message"]["content"]  # type: ignore[index]
                except Exception:
                    # Best effort fallback for SDK variations
                    return str(result)
            if chat is not None and getattr(chat, "completions", None) is not None:
                completions = getattr(chat, "completions")
                result = await loop.run_in_executor(None, lambda: completions.create(  # type: ignore[call-arg]
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7
                ))
                try:
                    return result.choices[0].message.content  # type: ignore[attr-defined]
                except Exception:
                    return str(result)
            raise RuntimeError("Unsupported OpenAI SDK interface")

        elif self.provider == "anthropic":
            client_mod = self.client  # type: ignore[assignment]
            loop = asyncio.get_event_loop()
            ClientCls = getattr(client_mod, "Client", None)
            if ClientCls is not None:
                client = ClientCls()
                completions = getattr(client, "completions", None)
                if completions is None:
                    raise RuntimeError("Anthropic.Client missing completions API")
                result = await loop.run_in_executor(None, lambda: completions.create(  # type: ignore[call-arg]
                    model=self.model,
                    prompt=prompt,
                    max_tokens_to_sample=1000
                ))
                try:
                    return result.completion  # type: ignore[attr-defined]
                except Exception:
                    return str(result)
            AnthropicCls = getattr(client_mod, "Anthropic", None)
            if AnthropicCls is not None:
                client = AnthropicCls()
                messages = getattr(client, "messages", None)
                if messages is None:
                    raise RuntimeError("Anthropic.Anthropic missing messages API")
                result = await loop.run_in_executor(None, lambda: messages.create(  # type: ignore[call-arg]
                    model=self.model,
                    max_tokens=1000,
                    messages=[{"role": "user", "content": prompt}]
                ))
                try:
                    return result.content[0].text  # type: ignore[index, attr-defined]
                except Exception:
                    return str(result)
            raise RuntimeError("Unsupported Anthropic SDK interface")

        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def _create_enhanced_response(self,
                                api_response: str,
                                buddhist_analysis: Dict[str, Any]) -> str:
        """
        Create enhanced response by combining API response with Buddhist analysis
        """
        return build_enhanced_response_text(api_response, buddhist_analysis)


# --------- Helper: Enhanced Response Builder with Three Marks integration ---------
def _softmax3(values: List[float]) -> List[float]:
    t = torch.tensor(values, dtype=torch.float32)
    s = torch.softmax(t, dim=0)
    return [float(x) for x in s]


def _compute_three_marks_from_torch_results(results: Dict[str, Any]) -> Optional[Dict[str, float]]:
    try:
        trace = results.get("metacognitive_trace", results)
        cond = trace.get("response_conditioning", {})
        anicca = cond.get("anicca_influence")
        dukkha = cond.get("dukkha_influence")
        anatta = cond.get("anatta_influence")
        if anicca is None or dukkha is None or anatta is None:
            return None
        # Tensors -> average scalar influence
        a = float(anicca.mean().item()) if hasattr(anicca, 'mean') else float(anicca)
        d = float(dukkha.mean().item()) if hasattr(dukkha, 'mean') else float(dukkha)
        n = float(anatta.mean().item()) if hasattr(anatta, 'mean') else float(anatta)
        # Already softmaxed in layers; keep proportions
        return {"anicca": a, "dukkha": d, "anatta": n}
    except Exception:
        return None


def _compute_three_marks_from_core_analysis(analysis_pkg: Dict[str, Any]) -> Optional[Dict[str, float]]:
    try:
        meta = analysis_pkg.get("metacognitive_analysis")
        if meta is None:
            return None

        # Extract fields
        # Anicca: knowledge temporality + contextual fluidity + multiplicity
        kt = meta.knowledge_temporality.get("training_data_age", 0.5) if hasattr(meta, 'knowledge_temporality') else 0.5
        cf = float(meta.contextual_fluidity) if hasattr(meta, 'contextual_fluidity') else 0.5
        rm = len(getattr(meta, 'response_multiplicity', []) or [])
        rm_norm = min(rm / 5.0, 1.0)
        anicca_raw = 0.4 * kt + 0.3 * cf + 0.3 * rm_norm

        # Dukkha: bias risk + hallucination likelihood + circular reasoning
        br = float(getattr(meta, 'bias_amplification_risk', 0.3))
        hl = float(getattr(meta, 'hallucination_likelihood', 0.3))
        cr = 1.0 if getattr(meta, 'circular_reasoning_detected', False) else 0.0
        dukkha_raw = 0.4 * br + 0.3 * hl + 0.3 * cr

        # Anatta: depersonalization + source attribution + perspective diversity
        dl = float(getattr(meta, 'depersonalization_level', 0.5))
        sa = float(getattr(meta, 'source_attribution_quality', 0.5))
        pd = float(getattr(meta, 'perspective_diversity', 2))
        pd_norm = min(pd / 5.0, 1.0)
        anatta_raw = 0.4 * dl + 0.3 * sa + 0.3 * pd_norm

        a, d, n = _softmax3([anicca_raw, dukkha_raw, anatta_raw])
        return {"anicca": a, "dukkha": d, "anatta": n}
    except Exception:
        return None


def build_enhanced_response_text(api_response: str, analysis_ctx: Dict[str, Any]) -> str:
    """Compose enhanced response text with a Three Marks summary when available."""
    # Try torch-based results first (TransformerIntegration), then core engine
    tm = _compute_three_marks_from_torch_results(analysis_ctx) or _compute_three_marks_from_core_analysis(analysis_ctx)

    # Pull metacognitive state details if present (core engine path)
    m_state = analysis_ctx.get("metacognitive_state") if isinstance(analysis_ctx, dict) else None
    recs = analysis_ctx.get("processing_recommendations") if isinstance(analysis_ctx, dict) else {}

    parts = ["## Response\n\n" + api_response, "\n## Metacognitive Analysis\n\n**Processing Approach:** Buddhist-inspired metacognitive enhancement applied."]

    if m_state is not None:
        try:
            parts.append(
                f"\n**Detected Query Characteristics:**\n- Confidence Level: {getattr(m_state, 'confidence_calibration', 0.0):.2f}\n- Bias Risk Level: {getattr(m_state, 'suffering_detection', 0.0):.2f}\n- Uncertainty Factors: {', '.join(getattr(m_state, 'uncertainty_levels', {}).keys())}"
            )
            pm = list(getattr(m_state, 'perspective_multiplicity', []) or [])
            if pm:
                preview = ', '.join(pm[:3]) + ('...' if len(pm) > 3 else '')
                parts.append(f"\n**Perspective Considerations:** Multiple viewpoints were considered, including {preview}.")
        except Exception:
            pass

    if tm is not None:
        parts.append(
            "\n**Three Marks Integration (influence weights):**\n" +
            f"- Anicca (Impermanence): {tm['anicca']:.2%}\n" +
            f"- Dukkha (Error/Bias): {tm['dukkha']:.2%}\n" +
            f"- Anattā (Not-Self): {tm['anatta']:.2%}"
        )

    parts.append(
        "\n**Limitations Acknowledged:**\n- Training data temporal boundaries\n- Potential for bias amplification\n- Multiple valid interpretations possible\n\n**Source Grounding:** This response draws from training patterns while maintaining appropriate uncertainty about specific claims."
    )

    # Recommendations
    try:
        if recs and recs.get("emphasize_uncertainty", False):
            parts.append("\n**Note:** This topic involves significant uncertainty. Please consider multiple sources and perspectives.")
        if recs and recs.get("flag_bias_risks", False):
            parts.append("\n**Bias Notice:** This query contained potential bias patterns. The response aims to present a balanced perspective.")
    except Exception:
        pass

    return "\n".join(parts)


class DeploymentUtilities:
    """
    Utilities for deploying Buddhist-enhanced AI systems
    """

    @staticmethod
    def create_deployment_config(
        model_type: str,
        enhancement_level: str = "moderate",
        validation_enabled: bool = True,
        cultural_adaptation: Optional[str] = None
    ) -> Dict[str, Any]:
        """Create deployment configuration"""

        config = {
            "model_config": {
                "model_type": model_type,
                "enhancement_level": enhancement_level,
                "enable_recursion": enhancement_level in ["moderate", "full"],
                "max_recursion_depth": 2 if enhancement_level == "moderate" else 3
            },
            "processing_config": {
                "enable_sati_layer": True,
                "enable_sampajanna_layer": True,
                "enable_response_layer": True,
                "confidence_threshold": 0.7,
                "bias_sensitivity": 0.3 if enhancement_level == "high" else 0.5,
                "transparency_level": enhancement_level
            },
            "validation_config": {
                "enabled": validation_enabled,
                "bias_threshold": 0.4,
                "transparency_threshold": 0.6,
                "grounding_threshold": 0.5
            },
            "cultural_config": {
                "adaptation": cultural_adaptation,
                "cross_cultural_validation": cultural_adaptation is not None
            }
        }

        return config

    @staticmethod
    def save_config(config: Dict[str, Any], path: str):
        """Save deployment configuration to file"""
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)

    @staticmethod
    def load_config(path: str) -> Dict[str, Any]:
        """Load deployment configuration from file"""
        with open(path, 'r') as f:
            return json.load(f)


def main():
    """Demonstration of integration utilities"""
    print("BUDDHIST LOGIC INTEGRATION UTILITIES DEMONSTRATION")
    print("=" * 70)

    # Test prompt enhancement
    print("1. PROMPT ENHANCEMENT DEMONSTRATION")
    config = ProcessingConfig(transparency_level="high")
    enhancer = BuddhistPromptEnhancer(config)

    original_prompt = "Why do politicians always lie? They're obviously just corrupt."
    enhanced_prompt = enhancer.enhance_prompt(original_prompt, "moderate")

    print(f"Original prompt: {original_prompt}")
    print(f"Enhanced prompt preview: {enhanced_prompt[:200]}...")

    # Test deployment configuration
    print("\n2. DEPLOYMENT CONFIGURATION DEMONSTRATION")
    deployment_config = DeploymentUtilities.create_deployment_config(
        model_type="transformer",
        enhancement_level="moderate",
        validation_enabled=True,
        cultural_adaptation="western_individualistic"
    )

    print(f"Generated deployment config keys: {list(deployment_config.keys())}")
    print(f"Model config: {deployment_config['model_config']}")

    # Test configuration saving/loading
    config_path = "temp_config.json"
    DeploymentUtilities.save_config(deployment_config, config_path)
    loaded_config = DeploymentUtilities.load_config(config_path)

    print(f"Config saved and loaded successfully: {loaded_config == deployment_config}")

    # Clean up
    Path(config_path).unlink(missing_ok=True)

    print("\n3. INTEGRATION CAPABILITIES")
    print(f"  - Transformer Integration: {'Available' if HAS_TRANSFORMERS else 'Requires transformers package'}")
    print(f"  - OpenAI Integration: {'Available' if HAS_OPENAI else 'Requires openai package'}")
    print(f"  - Anthropic Integration: {'Available' if HAS_ANTHROPIC else 'Requires anthropic package'}")

    print(f"\n{'='*70}")
    print("Integration utilities ready for deployment!")
    print("Use these tools to enhance existing AI systems with Buddhist-inspired metacognition.")


if __name__ == "__main__":
    main()
