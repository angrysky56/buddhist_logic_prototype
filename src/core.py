"""
Core Buddhist Logic Engine Implementation
Functional Metacognitive Enhancement for AI Systems

This module implements the core three-layer metacognitive processing architecture
inspired by Buddhist contemplative psychology (Sati and Sampajañña) with modern
AI techniques including attention mechanisms, uncertainty quantification, and
recursive metacognitive loops.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import logging
from abc import ABC, abstractmethod
import json

logger = logging.getLogger(__name__)


class ProcessingLayer(Enum):
    """Buddhist-inspired processing layers"""
    SATI = "bare_attention"              # Mindful awareness layer
    SAMPAJANNA = "clear_comprehension"   # Analytical understanding layer
    CONDITIONED = "response_generation"   # Skillful response layer


@dataclass
class MetacognitiveState:
    """Represents the current metacognitive state of the system"""
    attention_weights: np.ndarray
    uncertainty_levels: Dict[str, float]
    bias_indicators: Dict[str, float]
    perspective_multiplicity: List[str]
    confidence_calibration: float
    impermanence_awareness: float
    suffering_detection: float  # dukkha - error/bias detection
    non_self_grounding: float  # anatta - depersonalization level


@dataclass
class QueryAnalysis:
    """Analysis of user query through bare attention processing"""
    explicit_request: str
    implicit_assumptions: List[str]
    emotional_loading: float
    logical_fallacies: List[str]
    entity_relationships: Dict[str, List[str]]
    bias_patterns: Dict[str, float]
    uncertainty_markers: List[str]


@dataclass
class MetacognitiveAnalysis:
    """Three Marks of Existence analysis"""
    # Anicca (Impermanence) Analysis
    knowledge_temporality: Dict[str, float]  # How outdated is information
    response_multiplicity: List[str]         # Alternative valid responses
    contextual_fluidity: float               # How context-dependent

    # Dukkha (Suffering/Error) Analysis
    bias_amplification_risk: float
    hallucination_likelihood: float
    circular_reasoning_detected: bool

    # Anatta (Not-Self) Analysis
    source_attribution_quality: float
    perspective_diversity: int
    depersonalization_level: float


class AttentionMechanism:
    """
    Implements attention mechanism inspired by Buddhist mindfulness (Sati)
    for objective, non-reactive processing of input queries
    """

    def __init__(self, embed_dim: int = 768, num_heads: int = 8):
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def apply_bare_attention(self, query_embedding: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Apply bare attention processing - objective observation without interpretation

        Returns:
            processed_embedding: Attention-processed embedding
            attention_weights: Attention weight distribution for interpretability
        """
        # Self-attention to identify key components without bias
        attended_output, attention_weights = self.attention(
            query_embedding, query_embedding, query_embedding
        )

        # Convert attention weights to numpy for analysis
        attention_np = attention_weights.detach().numpy()

        return attended_output, attention_np

    def detect_emotional_loading(self, attention_weights: np.ndarray) -> float:
        """
        Detect emotional loading in query based on attention patterns
        High variance in attention often indicates emotional content
        """
        attention_variance = np.var(attention_weights)
        # Normalize to 0-1 range
        emotional_loading = min(attention_variance * 10, 1.0)
        return float(emotional_loading)


class UncertaintyQuantifier:
    """
    Bayesian-inspired uncertainty quantification for metacognitive awareness
    """

    def __init__(self):
        self.epistemic_threshold = 0.3  # Knowledge boundary awareness
        self.aleatoric_threshold = 0.2  # Inherent randomness awareness

    def quantify_epistemic_uncertainty(self, query_analysis: QueryAnalysis) -> float:
        """
        Quantify epistemic uncertainty (knowledge limitations)
        Based on query complexity, domain boundaries, temporal factors
        """
        # Factors contributing to epistemic uncertainty
        complexity_factor = len(query_analysis.entity_relationships) / 10.0
        temporal_factor = 0.5 if "recent" in query_analysis.explicit_request.lower() else 0.1
        domain_ambiguity = len(query_analysis.uncertainty_markers) / 5.0

        epistemic_uncertainty = min(complexity_factor + temporal_factor + domain_ambiguity, 1.0)
        return float(epistemic_uncertainty)

    def quantify_aleatoric_uncertainty(self, query_analysis: QueryAnalysis) -> float:
        """
        Quantify aleatoric uncertainty (inherent randomness/multiple valid answers)
        """
        # Factors indicating multiple valid responses
        subjective_markers = ["opinion", "believe", "think", "feel", "prefer"]
        subjective_count = sum(1 for marker in subjective_markers
                             if marker in query_analysis.explicit_request.lower())

        aleatoric_uncertainty = min(subjective_count / len(subjective_markers), 1.0)
        return float(aleatoric_uncertainty)


class BiasDetector:
    """
    Sophisticated bias detection using both rule-based and pattern-based approaches
    """

    def __init__(self):
        self.bias_patterns = {
            "confirmation": ["proves", "obviously", "clearly shows", "undoubtedly"],
            "emotional_loading": ["terrible", "amazing", "shocking", "outrageous"],
            "false_certainty": ["always", "never", "all", "none", "every"],
            "strawman": ["so you're saying", "your position is", "you believe"],
            "loaded_language": ["extremist", "radical", "naive", "ignorant"]
        }

    def detect_query_bias(self, query: str) -> Dict[str, float]:
        """
        Detect various bias patterns in user query

        Returns:
            Dictionary mapping bias types to strength scores (0-1)
        """
        query_lower = query.lower()
        bias_scores = {}

        for bias_type, patterns in self.bias_patterns.items():
            matches = sum(1 for pattern in patterns if pattern in query_lower)
            # Normalize by pattern count to get 0-1 score
            bias_scores[bias_type] = min(matches / len(patterns), 1.0)

        return bias_scores

    def assess_amplification_risk(self, query_bias: Dict[str, float],
                                response_content: str) -> float:
        """
        Assess risk that response amplifies query biases
        """
        response_lower = response_content.lower()
        amplification_score = 0.0

        for bias_type, query_strength in query_bias.items():
            if query_strength > 0.3:  # Only check significant biases
                patterns = self.bias_patterns[bias_type]
                response_matches = sum(1 for pattern in patterns if pattern in response_lower)
                response_strength = min(response_matches / len(patterns), 1.0)

                # Amplification occurs when response bias > query bias
                if response_strength > query_strength:
                    amplification_score += (response_strength - query_strength)

        return min(amplification_score, 1.0)


class PerspectiveGenerator:
    """
    Generates multiple perspectives for balanced response generation
    Inspired by Buddhist emphasis on seeing from multiple viewpoints
    """

    def __init__(self):
        self.perspective_frameworks = [
            "consequentialist",    # Focus on outcomes
            "deontological",      # Focus on duties/rules
            "virtue_ethics",      # Focus on character
            "cultural_relativist", # Cultural context sensitivity
            "pragmatic",          # Practical considerations
            "phenomenological"    # Lived experience focus
        ]

    def generate_perspectives(self, query_analysis: QueryAnalysis) -> List[str]:
        """
        Generate multiple valid perspectives based on query content
        """
        perspectives = []

        # Determine relevant frameworks based on query type
        if any(word in query_analysis.explicit_request.lower()
               for word in ["should", "ought", "right", "wrong", "moral"]):
            perspectives.extend(["consequentialist", "deontological", "virtue_ethics"])

        if any(word in query_analysis.explicit_request.lower()
               for word in ["culture", "society", "tradition", "custom"]):
            perspectives.append("cultural_relativist")

        if any(word in query_analysis.explicit_request.lower()
               for word in ["practical", "useful", "works", "effective"]):
            perspectives.append("pragmatic")

        if any(word in query_analysis.explicit_request.lower()
               for word in ["experience", "feel", "lived", "personal"]):
            perspectives.append("phenomenological")

        # Ensure at least 2 perspectives for balance
        if len(perspectives) < 2:
            perspectives.extend(self.perspective_frameworks[:2])

        return list(set(perspectives))  # Remove duplicates


class ConfidenceCalibrator:
    """
    Calibrates confidence levels based on epistemic and aleatoric uncertainty
    """

    def __init__(self):
        self.calibration_factors = {
            "knowledge_age": 0.2,      # How recent is training knowledge
            "domain_expertise": 0.3,   # Confidence in domain
            "query_clarity": 0.2,      # How clear the query is
            "response_grounding": 0.3  # How well grounded the response
        }

    def calibrate_confidence(self,
                           epistemic_uncertainty: float,
                           aleatoric_uncertainty: float,
                           query_analysis: QueryAnalysis) -> float:
        """
        Calculate calibrated confidence level (0-1)
        Higher uncertainty leads to lower confidence
        """
        # Base confidence starts high and gets reduced by uncertainty
        base_confidence = 0.8

        # Reduce confidence based on uncertainties
        epistemic_reduction = epistemic_uncertainty * 0.4
        aleatoric_reduction = aleatoric_uncertainty * 0.3

        # Additional reductions for specific factors
        complexity_reduction = min(len(query_analysis.entity_relationships) / 20.0, 0.2)

        total_confidence = base_confidence - epistemic_reduction - aleatoric_reduction - complexity_reduction

        return max(total_confidence, 0.1)  # Minimum confidence threshold


class BuddhistLogicEngine:
    """
    Main engine implementing the three-layer Buddhist-inspired architecture
    """

    def __init__(self, embed_dim: int = 768):
        self.attention_mechanism = AttentionMechanism(embed_dim)
        self.uncertainty_quantifier = UncertaintyQuantifier()
        self.bias_detector = BiasDetector()
        self.perspective_generator = PerspectiveGenerator()
        self.confidence_calibrator = ConfidenceCalibrator()

        logger.info("Buddhist Logic Engine initialized")

    def layer_1_sati(self, query: str) -> QueryAnalysis:
        """
        Layer 1: Sati (Bare Attention) Processing
        Objective analysis without interpretive overlay
        """
        # Basic query parsing (would use more sophisticated NLP in production)
        explicit_request = query.strip()

        # Detect bias patterns
        bias_patterns = self.bias_detector.detect_query_bias(query)

        # Simple entity extraction (placeholder - would use NER in production)
        words = query.lower().split()
        entity_relationships = {"main_entities": [w for w in words if len(w) > 4]}

        # Identify uncertainty markers
        uncertainty_markers = [word for word in ["maybe", "perhaps", "might", "could"]
                              if word in query.lower()]

        # Detect implicit assumptions (basic pattern matching)
        assumption_patterns = ["obviously", "clearly", "everyone knows", "it's common sense"]
        implicit_assumptions = [pattern for pattern in assumption_patterns
                               if pattern in query.lower()]

        # Calculate emotional loading
        emotional_loading = sum(bias_patterns.values()) / len(bias_patterns)

        # Basic fallacy detection
        logical_fallacies = []
        if any(word in query.lower() for word in ["always", "never", "all"]):
            logical_fallacies.append("overgeneralization")
        if "because" in query.lower() and "therefore" in query.lower():
            logical_fallacies.append("potential_correlation_causation")

        return QueryAnalysis(
            explicit_request=explicit_request,
            implicit_assumptions=implicit_assumptions,
            emotional_loading=emotional_loading,
            logical_fallacies=logical_fallacies,
            entity_relationships=entity_relationships,
            bias_patterns=bias_patterns,
            uncertainty_markers=uncertainty_markers
        )

    def layer_2_sampajanna(self, query_analysis: QueryAnalysis) -> MetacognitiveAnalysis:
        """
        Layer 2: Sampajañña (Clear Comprehension) - Three Marks Analysis
        """
        # Anicca (Impermanence) Analysis
        knowledge_temporality = {
            "training_data_age": 0.5,  # Training data recency
            "query_temporal_markers": len([w for w in ["recent", "current", "latest", "now"]
                                         if w in query_analysis.explicit_request.lower()]) / 4.0
        }

        # Generate alternative valid responses
        perspectives = self.perspective_generator.generate_perspectives(query_analysis)
        response_multiplicity = [f"{p}_perspective" for p in perspectives]

        # Context fluidity assessment
        contextual_fluidity = min(len(query_analysis.entity_relationships.get("main_entities", [])) / 5.0, 1.0)

        # Dukkha (Suffering/Error) Analysis
        bias_amplification_risk = sum(query_analysis.bias_patterns.values()) / len(query_analysis.bias_patterns)

        # Hallucination likelihood based on query specificity
        specific_patterns = ["in 2023", "according to", "the study shows", "data indicates"]
        specificity_score = sum(1 for pattern in specific_patterns
                               if pattern in query_analysis.explicit_request.lower())
        hallucination_likelihood = max(0.1, specificity_score / len(specific_patterns))

        # Circular reasoning detection
        circular_reasoning_detected = "because" in query_analysis.explicit_request.lower() and \
                                    len(query_analysis.logical_fallacies) > 0

        # Anatta (Not-Self) Analysis
        source_attribution_quality = 0.7  # Default - would calculate based on actual sources
        perspective_diversity = len(perspectives)
        depersonalization_level = 0.8     # High depersonalization for objective analysis

        return MetacognitiveAnalysis(
            knowledge_temporality=knowledge_temporality,
            response_multiplicity=response_multiplicity,
            contextual_fluidity=contextual_fluidity,
            bias_amplification_risk=bias_amplification_risk,
            hallucination_likelihood=hallucination_likelihood,
            circular_reasoning_detected=circular_reasoning_detected,
            source_attribution_quality=source_attribution_quality,
            perspective_diversity=perspective_diversity,
            depersonalization_level=depersonalization_level
        )

    def layer_3_conditioned_response(self,
                                   query_analysis: QueryAnalysis,
                                   metacognitive_analysis: MetacognitiveAnalysis) -> Dict[str, Any]:
        """
        Layer 3: Conditioned Response Generation
        Transparent, grounded output with appropriate uncertainty
        """
        # Calculate uncertainties
        epistemic_uncertainty = self.uncertainty_quantifier.quantify_epistemic_uncertainty(query_analysis)
        aleatoric_uncertainty = self.uncertainty_quantifier.quantify_aleatoric_uncertainty(query_analysis)

        # Calibrate confidence
        confidence = self.confidence_calibrator.calibrate_confidence(
            epistemic_uncertainty, aleatoric_uncertainty, query_analysis
        )

        # Generate metacognitive state
        metacognitive_state = MetacognitiveState(
            attention_weights=np.random.random(10),  # Placeholder
            uncertainty_levels={
                "epistemic": epistemic_uncertainty,
                "aleatoric": aleatoric_uncertainty
            },
            bias_indicators=query_analysis.bias_patterns,
            perspective_multiplicity=metacognitive_analysis.response_multiplicity,
            confidence_calibration=confidence,
            impermanence_awareness=metacognitive_analysis.contextual_fluidity,
            suffering_detection=metacognitive_analysis.bias_amplification_risk,
            non_self_grounding=metacognitive_analysis.depersonalization_level
        )

        # Process transparency report
        transparency_report = {
            "processing_layers": ["sati_analysis", "sampajanna_evaluation", "conditioned_generation"],
            "detected_biases": list(query_analysis.bias_patterns.keys()),
            "uncertainty_factors": ["knowledge_temporality", "response_multiplicity"],
            "perspective_frameworks": metacognitive_analysis.response_multiplicity,
            "confidence_level": confidence,
            "limitations_acknowledged": [
                "training_data_cutoff",
                "potential_bias_amplification",
                "multiple_valid_interpretations"
            ]
        }

        return {
            "metacognitive_state": metacognitive_state,
            "transparency_report": transparency_report,
            "query_analysis": query_analysis,
            "metacognitive_analysis": metacognitive_analysis,
            "processing_recommendations": {
                "emphasize_uncertainty": epistemic_uncertainty > 0.5,
                "include_multiple_perspectives": len(metacognitive_analysis.response_multiplicity) > 2,
                "flag_bias_risks": metacognitive_analysis.bias_amplification_risk > 0.4,
                "ground_in_sources": metacognitive_analysis.hallucination_likelihood > 0.3
            }
        }

    def process_query(self, query: str) -> Dict[str, Any]:
        """
        Main processing pipeline: Query -> Three Layers -> Enhanced Response
        """
        logger.info(f"Processing query through Buddhist Logic Engine: {query[:50]}...")

        # Layer 1: Bare Attention Processing
        query_analysis = self.layer_1_sati(query)
        logger.debug(f"Layer 1 complete: detected {len(query_analysis.bias_patterns)} bias patterns")

        # Layer 2: Clear Comprehension Analysis
        metacognitive_analysis = self.layer_2_sampajanna(query_analysis)
        logger.debug(f"Layer 2 complete: {metacognitive_analysis.perspective_diversity} perspectives identified")

        # Layer 3: Conditioned Response Generation
        response_package = self.layer_3_conditioned_response(query_analysis, metacognitive_analysis)
        logger.debug(f"Layer 3 complete: confidence={response_package['metacognitive_state'].confidence_calibration:.2f}")

        return response_package


def main():
    """Example usage of the Buddhist Logic Engine"""
    engine = BuddhistLogicEngine()

    # Example query with potential bias
    test_query = "Why are all politicians corrupt? Clearly they only care about power and money."

    result = engine.process_query(test_query)

    print("=" * 60)
    print("BUDDHIST LOGIC ENGINE - METACOGNITIVE ANALYSIS")
    print("=" * 60)

    print(f"\nOriginal Query: {test_query}")

    print("\nLayer 1 (Sati) - Bare Attention Analysis:")
    print(f"  Bias patterns detected: {result['query_analysis'].bias_patterns}")
    print(f"  Emotional loading: {result['query_analysis'].emotional_loading:.2f}")
    print(f"  Logical fallacies: {result['query_analysis'].logical_fallacies}")

    print("\nLayer 2 (Sampajañña) - Three Marks Analysis:")
    print(f"  Bias amplification risk: {result['metacognitive_analysis'].bias_amplification_risk:.2f}")
    print(f"  Perspective diversity: {result['metacognitive_analysis'].perspective_diversity}")
    print(f"  Context fluidity: {result['metacognitive_analysis'].contextual_fluidity:.2f}")

    print("\nLayer 3 - Conditioned Response:")
    print(f"  Confidence level: {result['metacognitive_state'].confidence_calibration:.2f}")
    print(f"  Epistemic uncertainty: {result['metacognitive_state'].uncertainty_levels['epistemic']:.2f}")
    print(f"  Processing recommendations: {result['processing_recommendations']}")

    print("\nTransparency Report:")
    for key, value in result['transparency_report'].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
