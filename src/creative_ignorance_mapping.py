"""
Creative Ignorance Mapping Extension
Applies ignorance detection to artistic and metaphorical domains
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import networkx as nx
from src.ignorance_mapping import ContemplativeIgnoranceMapper

@dataclass
class CreativeVoid:
    """Represents a knowledge void in creative/artistic domain"""
    void_type: str  # "metaphorical", "aesthetic", "symbolic", "creative"
    description: str
    source_domain: Optional[str] = None
    target_domain: Optional[str] = None
    cultural_context: Optional[str] = None
    severity: float = 0.0
    creative_potential: float = 0.0  # How much creative constraint this void could generate
    probe_questions: Optional[List[str]] = None

    def __post_init__(self):
        if self.probe_questions is None:
            self.probe_questions = []

class CreativeIgnoranceMapper(ContemplativeIgnoranceMapper):
    """Extends base ignorance mapping to creative domains"""

    def __init__(self):
        super().__init__()
        self.creative_void_patterns = {
            'metaphorical': [
                'assumes metaphor without examining mapping',
                'uses dead metaphor without awareness',
                'mixes inconsistent metaphorical frameworks'
            ],
            'aesthetic': [
                'claims universal beauty without cultural context',
                'assumes taste preferences are objective',
                'ignores historical aesthetic evolution'
            ],
            'symbolic': [
                'uses symbols without tracing meaning origins',
                'assumes shared symbolic understanding',
                'ignores symbol evolution across contexts'
            ],
            'creative': [
                'unknown why certain combinations resonate',
                'missing generative principles',
                'unexplained emergence of novelty'
            ]
        }

    def map_creative_ignorance(self, creative_input: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        """Detect knowledge voids in creative/artistic content"""

        # First run base ignorance mapping
        base_analysis = self.map_ignorance(creative_input, context or {})

        # Then add creative-specific void detection
        creative_voids = self._detect_creative_voids(creative_input)

        # Generate creative constraints from voids
        constraints = self._generate_creative_constraints(creative_voids)

        # Add autonomous exploration prompts
        exploration_prompts = self._generate_exploration_prompts(creative_voids)

        return {
            **base_analysis,
            'creative_voids': creative_voids,
            'creative_constraints': constraints,
            'autonomous_exploration': exploration_prompts,
            'creative_potential_score': self._calculate_creative_potential(creative_voids)
        }

    def _detect_creative_voids(self, input_text: str) -> List[CreativeVoid]:
        """Detect creative-domain specific knowledge voids"""
        voids = []

        # Detect metaphorical voids
        if self._contains_metaphor_patterns(input_text):
            metaphor_voids = self._detect_metaphorical_voids(input_text)
            voids.extend(metaphor_voids)

        # Detect aesthetic assumption voids
        if self._contains_aesthetic_claims(input_text):
            aesthetic_voids = self._detect_aesthetic_voids(input_text)
            voids.extend(aesthetic_voids)

        # Detect symbolic voids
        if self._contains_symbolic_content(input_text):
            symbolic_voids = self._detect_symbolic_voids(input_text)
            voids.extend(symbolic_voids)

        return voids

    def _detect_symbolic_voids(self, input_text: str) -> List[CreativeVoid]:
        """Identify where symbolic meanings are unexamined or assumed"""
        voids = []
        symbolic_indicators = ['symbol', 'represents', 'stands for', 'embodies']
        for indicator in symbolic_indicators:
            if indicator in input_text.lower():
                voids.append(CreativeVoid(
                    void_type="symbolic",
                    description=f"Symbolic content detected: '{indicator}'",
                    severity=0.6,
                    creative_potential=0.7,
                    probe_questions=[
                        f"What is the origin of the symbol '{indicator}' in this context?",
                        f"Is the meaning of '{indicator}' shared by all audiences?",
                        f"How has the meaning of '{indicator}' changed over time?"
                    ]
                ))
        return voids

    def _detect_metaphorical_voids(self, input_text: str) -> List[CreativeVoid]:
        """Identify where metaphorical mappings are unclear or unexamined"""
        voids = []

        # Look for mixed metaphors
        if self._detect_mixed_metaphors(input_text):
            voids.append(CreativeVoid(
                void_type="metaphorical",
                description="Mixed metaphorical frameworks detected",
                severity=0.7,
                creative_potential=0.8,
                probe_questions=[
                    "Which metaphorical framework is primary?",
                    "How do these metaphors interact or conflict?",
                    "What would happen if we used only one metaphorical system?"
                ]
            ))

        # Look for dead metaphors used unconsciously
        dead_metaphors = self._detect_dead_metaphors(input_text)
        for metaphor in dead_metaphors:
            voids.append(CreativeVoid(
                void_type="metaphorical",
                description=f"Dead metaphor '{metaphor}' used without examination",
                severity=0.5,
                creative_potential=0.6,
                probe_questions=[
                    "What was the original mapping for '{metaphor}'?",
                    "Is this metaphor still useful or just habitual?",
                    "What alternative metaphors could express this idea?"
                ]
            ))

        return voids

    def _generate_creative_constraints(self, voids: List[CreativeVoid]) -> List[str]:
        """Convert knowledge voids into creative challenges"""
        constraints = []

        for void in voids:
            if void.creative_potential > 0.6:
                if void.void_type == "metaphorical":
                    constraints.append("Create without using the metaphor framework you assumed")
                elif void.void_type == "aesthetic":
                    constraints.append(f"Challenge the aesthetic assumption: {void.description}")
                elif void.void_type == "symbolic":
                    constraints.append("Trace the symbol back to its experiential origin")
                elif void.void_type == "creative":
                    constraints.append(f"Explore why this resonates: {void.description}")

        return constraints

    def _generate_exploration_prompts(self, voids: List[CreativeVoid]) -> List[str]:
        """Generate autonomous exploration questions"""
        prompts = []

        for void in voids:
            if void.probe_questions:
                prompts.extend(void.probe_questions)

            # Add meta-exploration prompts
            prompts.append(f"What would I discover if I approached '{void.description}' from a completely different angle?")
            prompts.append(f"What am I assuming about '{void.description}' that I haven't examined?")

        return prompts

    def _calculate_creative_potential(self, voids: List[CreativeVoid]) -> float:
        """Calculate how much creative constraint potential exists"""
        if not voids:
            return 0.0

        total_potential = sum(void.creative_potential for void in voids)
        return min(total_potential / len(voids), 1.0)

    # Helper methods for detection patterns
    def _contains_metaphor_patterns(self, text: str) -> bool:
        metaphor_indicators = ['is', 'like', 'as', 'becomes', 'transforms into']
        return any(indicator in text.lower() for indicator in metaphor_indicators)

    def _contains_aesthetic_claims(self, text: str) -> bool:
        aesthetic_terms = ['beautiful', 'ugly', 'elegant', 'graceful', 'tasteful', 'artistic']
        return any(term in text.lower() for term in aesthetic_terms)

    def _contains_symbolic_content(self, text: str) -> bool:
        # This would be more sophisticated in practice
        symbolic_indicators = ['symbol', 'represents', 'stands for', 'embodies']
        return any(indicator in text.lower() for indicator in symbolic_indicators)

    def _detect_mixed_metaphors(self, text: str) -> bool:
        # Simplified detection - would need more sophisticated NLP
        return False  # Placeholder: implement actual mixed metaphor detection logic

    def _detect_dead_metaphors(self, text: str) -> List[str]:
        # Common dead metaphors that might be worth examining
        dead_metaphors = ['break the ice', 'time is money', 'argument is war']
        found = []
        for metaphor in dead_metaphors:
            if metaphor.lower() in text.lower():
                found.append(metaphor)
        return found

    def _detect_aesthetic_voids(self, input_text: str) -> List[CreativeVoid]:
        """Identify where aesthetic assumptions are unexamined"""
        voids = []
        aesthetic_terms = ['beautiful', 'ugly', 'elegant', 'graceful', 'tasteful', 'artistic']
        for term in aesthetic_terms:
            if term in input_text.lower():
                voids.append(CreativeVoid(
                    void_type="aesthetic",
                    description=f"Aesthetic assumption detected: '{term}'",
                    severity=0.6,
                    creative_potential=0.7,
                    probe_questions=[
                        f"How is '{term}' defined in this context?",
                        f"Is the perception of '{term}' universal or culturally specific?",
                        f"What would it mean to invert or challenge the idea of '{term}'?"
                    ]
                ))
        return voids


if __name__ == "__main__":
    # Example usage
    mapper = CreativeIgnoranceMapper()

    # Test with artistic content
    artistic_input = """
    This painting is universally beautiful because it captures the eternal struggle
    between light and darkness. The artist breaks new ground while standing on the
    shoulders of giants. Art is a window into the soul.
    """

    result = mapper.map_creative_ignorance(artistic_input)

    print("=== CREATIVE IGNORANCE ANALYSIS ===")
    print(f"Creative Potential Score: {result['creative_potential_score']:.2f}")
    print("\nDetected Creative Voids:")
    for void in result['creative_voids']:
        print(f"- {void.void_type.upper()}: {void.description} (severity: {void.severity})")
        for question in void.probe_questions[:2]:  # Show first 2 questions
            print(f"  ? {question}")

    print("\nGenerated Creative Constraints:")
    for constraint in result['creative_constraints'][:3]:  # Show first 3
        print(f"- {constraint}")

    print("\nAutonomous Exploration Prompts:")
    for prompt in result['autonomous_exploration'][:3]:  # Show first 3
        print(f"- {prompt}")
