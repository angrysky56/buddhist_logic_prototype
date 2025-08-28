"""
Metaphorical Entropy Mapping
Connects ignorance detection with entropy analysis of metaphorical structures
"""

from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
import math
from collections import Counter
from src.creative_ignorance_mapping import CreativeIgnoranceMapper, CreativeVoid

@dataclass
class MetaphoricalEntropyAnalysis:
    """Analysis of entropy patterns in metaphorical thinking"""
    semantic_entropy: float  # Complexity of meaning relationships
    structural_entropy: float  # Complexity of metaphorical mappings
    compression_ratio: float  # How much meaning is compressed into how little form
    resonance_potential: float  # Predicted emotional/cultural resonance
    entropy_gradients: List[Tuple[str, float]]  # Where entropy changes most rapidly
    hidden_frameworks: List[str]  # Detected invisible metaphorical structures

class MetaphoricalEntropyMapper(CreativeIgnoranceMapper):
    """Extends ignorance mapping to detect entropy patterns in metaphorical thinking"""

    def __init__(self):
        super().__init__()
        self.metaphor_frameworks = {
            'journey': ['path', 'destination', 'obstacles', 'progress', 'direction'],
            'war': ['battle', 'victory', 'defeat', 'weapons', 'strategy', 'enemy'],
            'container': ['inside', 'outside', 'boundaries', 'full', 'empty', 'contents'],
            'building': ['foundation', 'structure', 'levels', 'construction', 'collapse'],
            'organism': ['growth', 'health', 'disease', 'birth', 'death', 'evolution']
        }

    def analyze_metaphorical_entropy(self, text: str, context: Optional[Dict[str, Any]] = None) -> MetaphoricalEntropyAnalysis:
        """Comprehensive entropy analysis of metaphorical content"""

        # First run creative ignorance mapping
        ignorance_analysis = self.map_creative_ignorance(text, context or {})

        # Detect metaphorical frameworks in use
        active_frameworks = self._detect_active_frameworks(text)

        # Calculate different types of entropy
        semantic_entropy = self._calculate_semantic_entropy(text, active_frameworks)
        structural_entropy = self._calculate_structural_entropy(active_frameworks)
        compression_ratio = self._calculate_compression_ratio(text, semantic_entropy)

        # Find entropy gradients (where meaning density changes rapidly)
        entropy_gradients = self._find_entropy_gradients(text, active_frameworks)

        # Detect hidden frameworks (structures not explicitly present)
        hidden_frameworks = self._detect_hidden_frameworks(text, ignorance_analysis)

        # Predict resonance potential
        resonance_potential = self._predict_resonance(
            semantic_entropy, structural_entropy, compression_ratio
        )

        return MetaphoricalEntropyAnalysis(
            semantic_entropy=semantic_entropy,
            structural_entropy=structural_entropy,
            compression_ratio=compression_ratio,
            resonance_potential=resonance_potential,
            entropy_gradients=entropy_gradients,
            hidden_frameworks=hidden_frameworks
        )

    def _detect_active_frameworks(self, text: str) -> Dict[str, float]:
        """Detect which metaphorical frameworks are active in the text"""
        active = {}
        text_lower = text.lower()

        for framework, keywords in self.metaphor_frameworks.items():
            matches = sum(1 for keyword in keywords if keyword in text_lower)
            if matches > 0:
                # Strength based on keyword density and diversity
                strength = (matches / len(keywords)) * min(matches / len(text_lower.split()) * 10, 1.0)
                active[framework] = strength

        return active

    def _calculate_semantic_entropy(self, text: str, frameworks: Dict[str, float]) -> float:
        """Calculate entropy of semantic relationships"""
        if not frameworks:
            return 0.0

        # Shannon entropy of framework distribution
        total_strength = sum(frameworks.values())
        if total_strength == 0:
            return 0.0

        probabilities = [strength / total_strength for strength in frameworks.values()]
        entropy = -sum(p * math.log2(p) for p in probabilities if p > 0)

        # Normalize by maximum possible entropy for this number of frameworks
        max_entropy = math.log2(len(frameworks)) if len(frameworks) > 1 else 1.0
        return entropy / max_entropy

    def _calculate_structural_entropy(self, frameworks: Dict[str, float]) -> float:
        """Calculate entropy of metaphorical structure complexity"""
        if not frameworks:
            return 0.0

        # Structural entropy based on framework interactions
        num_frameworks = len(frameworks)
        framework_strength_variance = self._calculate_variance(list(frameworks.values()))

        # Higher entropy when multiple frameworks compete
        # Lower entropy when one framework dominates
        base_entropy = min(num_frameworks / 5.0, 1.0)  # Normalize to max 5 frameworks
        variance_factor = min(framework_strength_variance * 2, 1.0)

        return (base_entropy + variance_factor) / 2.0

    def _calculate_compression_ratio(self, text: str, semantic_entropy: float) -> float:
        """Calculate how much meaning is compressed into how little text"""
        word_count = len(text.split())

        if word_count == 0:
            return 0.0

        # Higher semantic entropy in fewer words = better compression
        # This is inverse of typical compression - we want high meaning density
        meaning_density = semantic_entropy / math.log(word_count + 1)

        return min(meaning_density * 2, 1.0)  # Normalize to 0-1

    def _find_entropy_gradients(self, text: str, frameworks: Dict[str, float]) -> List[Tuple[str, float]]:
        """Find where entropy changes most rapidly (creative hotspots)"""
        sentences = text.split('.')
        gradients = []

        prev_entropy = 0.0
        for i, sentence in enumerate(sentences):
            if sentence.strip():
                sentence_frameworks = self._detect_active_frameworks(sentence)
                sentence_entropy = self._calculate_semantic_entropy(sentence, sentence_frameworks)

                if i > 0:
                    gradient = abs(sentence_entropy - prev_entropy)
                    if gradient > 0.3:  # Significant entropy change
                        gradients.append((sentence.strip()[:50] + "...", gradient))

                prev_entropy = sentence_entropy

        # Return highest gradients first
        return sorted(gradients, key=lambda x: x[1], reverse=True)[:5]

    def _detect_hidden_frameworks(self, text: str, ignorance_analysis: Dict) -> List[str]:
        """Detect metaphorical frameworks that are implied but not explicit"""
        hidden = []

        # Look for voids that suggest hidden frameworks
        for void in ignorance_analysis.get('creative_voids', []):
            if void.void_type == 'metaphorical':
                # Analyze what framework might fill this void
                if 'direction' in void.description or 'progress' in void.description:
                    if 'journey' not in self._detect_active_frameworks(text):
                        hidden.append('journey (implied)')
                elif 'conflict' in void.description or 'opposition' in void.description:
                    if 'war' not in self._detect_active_frameworks(text):
                        hidden.append('war (implied)')
                elif 'boundary' in void.description or 'limit' in void.description:
                    if 'container' not in self._detect_active_frameworks(text):
                        hidden.append('container (implied)')

        return hidden

    def _predict_resonance(self, semantic_entropy: float, structural_entropy: float,
                         compression_ratio: float) -> float:
        """Predict how likely this metaphorical structure is to resonate"""

        # Sweet spot: moderate semantic entropy, low structural entropy, high compression
        ideal_semantic = 0.6  # Not too simple, not too complex
        ideal_structural = 0.3  # Coherent structure
        ideal_compression = 0.8  # High meaning density

        semantic_score = 1.0 - abs(semantic_entropy - ideal_semantic)
        structural_score = 1.0 - abs(structural_entropy - ideal_structural)
        compression_score = compression_ratio  # Higher is better

        # Weighted average
        resonance = (semantic_score * 0.4 + structural_score * 0.3 + compression_score * 0.3)
        return max(0.0, min(1.0, resonance))

    def _calculate_variance(self, values: List[float]) -> float:
        """Calculate variance of a list of values"""
        if not values:
            return 0.0
        mean = sum(values) / len(values)
        return sum((x - mean) ** 2 for x in values) / len(values)

    def generate_entropy_insights(self, analysis: MetaphoricalEntropyAnalysis) -> Dict[str, Any]:
        """Generate insights about the entropy patterns detected"""
        insights = {
            'entropy_diagnosis': self._diagnose_entropy_patterns(analysis),
            'creative_opportunities': self._identify_creative_opportunities(analysis),
            'framework_suggestions': self._suggest_framework_modifications(analysis),
            'resonance_optimization': self._suggest_resonance_optimization(analysis)
        }

        return insights

    def _diagnose_entropy_patterns(self, analysis: MetaphoricalEntropyAnalysis) -> str:
        """Diagnose what the entropy pattern suggests about the content"""
        if analysis.semantic_entropy > 0.8 and analysis.structural_entropy > 0.7:
            return "High chaos: Multiple competing frameworks create confusion"
        elif analysis.semantic_entropy < 0.2 and analysis.structural_entropy < 0.3:
            return "Over-simplified: May lack depth or creative tension"
        elif analysis.compression_ratio > 0.7 and analysis.resonance_potential > 0.6:
            return "Well-compressed meaning: Efficient metaphorical communication"
        elif analysis.semantic_entropy > 0.5 and analysis.structural_entropy < 0.4:
            return "Rich but coherent: Complex meaning within stable framework"
        else:
            return "Moderate complexity: Balanced metaphorical structure"

    def _identify_creative_opportunities(self, analysis: MetaphoricalEntropyAnalysis) -> List[str]:
        """Identify opportunities to enhance creative impact"""
        opportunities = []

        if analysis.compression_ratio < 0.4:
            opportunities.append("Increase meaning density - say more with fewer words")

        if analysis.semantic_entropy < 0.3:
            opportunities.append("Add metaphorical complexity - introduce tension or ambiguity")

        if analysis.structural_entropy > 0.6:
            opportunities.append("Unify metaphorical frameworks - reduce competing structures")

        if analysis.entropy_gradients:
            opportunities.append("Leverage entropy hotspots - expand on high-gradient areas")

        if analysis.hidden_frameworks:
            opportunities.append("Make implicit frameworks explicit - or vice versa")

        return opportunities

    def _suggest_framework_modifications(self, analysis: MetaphoricalEntropyAnalysis) -> List[str]:
        """Suggest ways to modify metaphorical frameworks"""
        suggestions = []

        if analysis.resonance_potential < 0.4:
            suggestions.append("Try a different primary metaphorical framework")
            suggestions.append("Strengthen the compression ratio through more precise language")

        if analysis.hidden_frameworks:
            suggestions.append("Consider making hidden frameworks explicit")
            suggestions.append("Or lean into the subtlety of implied frameworks")

        return suggestions

    def _suggest_resonance_optimization(self, analysis: MetaphoricalEntropyAnalysis) -> List[str]:
        """Suggest ways to optimize for resonance"""
        suggestions = []

        if analysis.resonance_potential > 0.7:
            suggestions.append("Strong resonance detected - consider this a successful pattern")
        elif analysis.resonance_potential < 0.4:
            suggestions.append("Low resonance - try simplifying structure or enriching semantics")
            suggestions.append("Consider cultural context - may resonate differently across audiences")
        else:
            suggestions.append("Moderate resonance - could be enhanced through better compression")

        return suggestions


if __name__ == "__main__":
    # Demonstration
    mapper = MetaphoricalEntropyMapper()

    test_texts = [
        "Art is a journey of self-discovery where each brushstroke battles the chaos within.",
        "The painting contains multiple universes, each color a different dimension of reality.",
        "Beauty is truth, truth beauty. That is all ye know on earth, and all ye need to know."
    ]

    print("METAPHORICAL ENTROPY ANALYSIS DEMONSTRATION")
    print("=" * 60)

    for i, text in enumerate(test_texts, 1):
        print(f"\nTEXT {i}: {text}")
        print("-" * 40)

        analysis = mapper.analyze_metaphorical_entropy(text)
        insights = mapper.generate_entropy_insights(analysis)

        print(f"Semantic Entropy: {analysis.semantic_entropy:.3f}")
        print(f"Structural Entropy: {analysis.structural_entropy:.3f}")
        print(f"Compression Ratio: {analysis.compression_ratio:.3f}")
        print(f"Resonance Potential: {analysis.resonance_potential:.3f}")

        print(f"\nDiagnosis: {insights['entropy_diagnosis']}")

        if analysis.entropy_gradients:
            print("Entropy Hotspots:")
            for gradient_text, gradient_value in analysis.entropy_gradients[:2]:
                print(f"  • {gradient_text} (gradient: {gradient_value:.3f})")

        if analysis.hidden_frameworks:
            print(f"Hidden Frameworks: {', '.join(analysis.hidden_frameworks)}")

        if insights['creative_opportunities']:
            print("Creative Opportunities:")
            for opp in insights['creative_opportunities'][:2]:
                print(f"  • {opp}")
