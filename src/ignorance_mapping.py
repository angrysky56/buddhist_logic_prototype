"""
Contemplative Ignorance Mapping Integration
Extends Buddhist Logic Engine with void detection capabilities

This module implements ignorance mapping principles adapted for personal/local
knowledge graphs using Buddhist contemplative awareness as the detection mechanism.
"""

import numpy as np
from typing import Dict, List, Tuple, Set, Optional, Any
from dataclasses import dataclass, field
import networkx as nx
from collections import defaultdict
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class VoidType(Enum):
    """Types of knowledge voids inspired by Three Marks of Existence"""
    TEMPORAL = "anicca_void"      # Knowledge gaps due to impermanence/change
    ERROR_BIAS = "dukkha_void"    # Gaps from errors, biases, suffering patterns
    CAUSAL = "anatta_void"        # Missing causal/attribution links
    STRUCTURAL = "dependent_origination_void"  # Missing interdependency understanding


@dataclass
class KnowledgeVoid:
    """Represents a detected void in understanding"""
    void_type: VoidType
    location: str                 # Where in reasoning/knowledge the void occurs
    severity: float              # 0-1 significance of this void
    indicators: List[str]        # What suggests this void exists
    potential_content: List[str] # Hypotheses about what might fill this void
    meditation_prompt: str       # Contemplative question for exploring this void


@dataclass
class PersonalKnowledgeGraph:
    """Dynamic knowledge graph built from user interactions"""
    concepts: Set[str] = field(default_factory=set)
    relationships: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    beliefs: Dict[str, float] = field(default_factory=dict)  # concept -> confidence
    assumptions: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    temporal_markers: Dict[str, str] = field(default_factory=dict)  # concept -> time context


class VoidDetector:
    """
    Detects structural voids in reasoning using contemplative attention principles
    """

    def __init__(self):
        self.attention_threshold = 0.3
        self.void_patterns = {
            VoidType.TEMPORAL: [
                "outdated", "recent", "current", "changing", "evolving",
                "was", "used to", "no longer", "nowadays"
            ],
            VoidType.ERROR_BIAS: [
                "always", "never", "all", "none", "obviously", "clearly",
                "everyone knows", "it's obvious", "definitely"
            ],
            VoidType.CAUSAL: [
                "because", "therefore", "so", "thus", "leads to", "causes",
                "results in", "due to", "follows from"
            ],
            VoidType.STRUCTURAL: [
                "independent", "separate", "isolated", "unrelated",
                "stands alone", "by itself", "not connected"
            ]
        }

    def detect_assumption_voids(self, query_analysis) -> List[KnowledgeVoid]:
        """Detect voids where assumptions are unexamined"""
        voids = []

        # Look for implicit assumptions in query
        assumption_indicators = [
            "obviously", "clearly", "everyone knows", "it's common sense",
            "of course", "naturally", "without question"
        ]

        if isinstance(query_analysis, str):
            query_text = query_analysis.lower()
        elif hasattr(query_analysis, 'explicit_request'):
            query_text = query_analysis.explicit_request.lower()
        else:
            raise ValueError("query_analysis must be a string or have an 'explicit_request' attribute")

        for indicator in assumption_indicators:
            if indicator in query_text:
                void = KnowledgeVoid(
                    void_type=VoidType.ERROR_BIAS,
                    location=f"Assumption at: '{indicator}'",
                    severity=0.7,
                    indicators=[indicator],
                    potential_content=[
                        "Examine the assumption behind this certainty",
                        "Consider alternative perspectives",
                        "Question the universality of this claim"
                    ],
                    meditation_prompt=f"What am I taking for granted when I say '{indicator}'?"
                )
                voids.append(void)

        return voids

    def detect_causal_voids(self, query_analysis) -> List[KnowledgeVoid]:
        """Detect missing causal links in reasoning"""
        voids = []
        if isinstance(query_analysis, str):
            query_text = query_analysis.lower()
        elif hasattr(query_analysis, 'explicit_request'):
            query_text = query_analysis.explicit_request.lower()
        else:
            raise ValueError("query_analysis must be a string or have an 'explicit_request' attribute")

        # Look for causal claims without adequate support
        causal_indicators = ["because", "therefore", "so", "thus", "leads to"]
        causal_count = sum(1 for indicator in causal_indicators if indicator in query_text)

        if causal_count > 0:
            # Check if causal chain is adequately supported
            evidence_indicators = ["study shows", "research indicates", "data suggests", "evidence"]
            evidence_count = sum(1 for indicator in evidence_indicators if indicator in query_text)

            if causal_count > evidence_count:
                void = KnowledgeVoid(
                    void_type=VoidType.CAUSAL,
                    location="Causal reasoning chain",
                    severity=0.6,
                    indicators=["unsupported_causal_claim"],
                    potential_content=[
                        "What evidence supports this causal relationship?",
                        "Are there alternative explanations?",
                        "What are the intermediate causal steps?"
                    ],
                    meditation_prompt="What am I assuming about cause and effect here?"
                )
                voids.append(void)

        return voids

    def detect_temporal_voids(self, query_analysis) -> List[KnowledgeVoid]:
        """Detect knowledge that may be temporally limited"""
        voids = []
        if isinstance(query_analysis, str):
            query_text = query_analysis.lower()
        elif hasattr(query_analysis, 'explicit_request'):
            query_text = query_analysis.explicit_request.lower()
        else:
            raise ValueError("query_analysis must be a string or have an 'explicit_request' attribute")

        temporal_indicators = ["recent", "current", "latest", "now", "today", "modern"]
        temporal_count = sum(1 for indicator in temporal_indicators if indicator in query_text)

        if temporal_count > 0:
            void = KnowledgeVoid(
                void_type=VoidType.TEMPORAL,
                location="Temporal knowledge claims",
                severity=0.5,
                indicators=temporal_indicators,
                potential_content=[
                    "How has this changed over time?",
                    "Is this knowledge current?",
                    "What are the historical patterns?"
                ],
                meditation_prompt="What am I assuming about the permanence of this knowledge?"
            )
            voids.append(void)

        return voids

    def detect_perspective_voids(self, query_analysis) -> List[KnowledgeVoid]:
        """Detect missing perspectives or viewpoints"""
        voids = []

        # Look for universalizing language that might indicate missing perspectives
        universal_indicators = ["everyone", "all", "people", "humans", "always", "never"]
        if isinstance(query_analysis, str):
            query_text = query_analysis.lower()
        elif hasattr(query_analysis, 'explicit_request'):
            query_text = query_analysis.explicit_request.lower()
        else:
            raise ValueError("query_analysis must be a string or have an 'explicit_request' attribute")

        universal_count = sum(1 for indicator in universal_indicators if indicator in query_text)

        if universal_count > 0:
            void = KnowledgeVoid(
                void_type=VoidType.STRUCTURAL,
                location="Perspective assumptions",
                severity=0.6,
                indicators=universal_indicators,
                potential_content=[
                    "Whose perspectives are missing?",
                    "What cultural contexts are not considered?",
                    "What alternative viewpoints exist?"
                ],
                meditation_prompt="What perspectives am I not seeing or considering?"
            )
            voids.append(void)

        return voids


class PersonalKnowledgeGraphBuilder:
    """
    Builds and maintains a personal knowledge graph from interactions
    """

    def __init__(self):
        self.graph = PersonalKnowledgeGraph()
        self.nx_graph = nx.DiGraph()  # NetworkX graph for topological analysis

    def extract_concepts(self, query_analysis) -> Set[str]:
        """Extract key concepts from query. Accepts either a string or an object with explicit_request."""
        if isinstance(query_analysis, str):
            query_text = query_analysis
        elif hasattr(query_analysis, 'explicit_request'):
            query_text = query_analysis.explicit_request
        else:
            raise ValueError("query_analysis must be a string or have an 'explicit_request' attribute")
        words = query_text.lower().split()
        concepts = {word for word in words if len(word) > 3 and word.isalpha()}
        return concepts

    def update_graph(self, query_analysis, metacognitive_analysis):
        """Update personal knowledge graph with new interaction"""
        # Extract concepts
        new_concepts = self.extract_concepts(query_analysis)
        self.graph.concepts.update(new_concepts)

        # Add to NetworkX graph
        for concept in new_concepts:
            if not self.nx_graph.has_node(concept):
                self.nx_graph.add_node(concept)

        # Extract relationships (simplified)
        concept_list = list(new_concepts)
        for i, concept1 in enumerate(concept_list):
            for concept2 in concept_list[i+1:]:
                # Add edge if concepts co-occur
                self.graph.relationships[concept1].append(concept2)
                self.nx_graph.add_edge(concept1, concept2)

        # Update beliefs based on confidence
        if isinstance(metacognitive_analysis, dict):
            confidence = metacognitive_analysis.get('source_attribution_quality', 0.5)
        elif hasattr(metacognitive_analysis, 'source_attribution_quality'):
            confidence = metacognitive_analysis.source_attribution_quality
        else:
            confidence = 0.5  # Default if not found
        for concept in new_concepts:
            self.graph.beliefs[concept] = confidence

    def detect_structural_holes(self) -> List[KnowledgeVoid]:
        """Use topological analysis to find structural holes in knowledge graph"""
        voids = []

        if self.nx_graph.number_of_nodes() < 3:
            return voids  # Need minimum nodes for meaningful analysis

        try:
            # Find components - disconnected areas suggest structural holes
            components = list(nx.connected_components(self.nx_graph.to_undirected()))

            if len(components) > 1:
                void = KnowledgeVoid(
                    void_type=VoidType.STRUCTURAL,
                    location="Disconnected knowledge areas",
                    severity=0.8,
                    indicators=["disconnected_components"],
                    potential_content=[
                        f"How might {components[0]} relate to {components[1]}?",
                        "What bridges these separate knowledge areas?",
                        "Are there hidden connections?"
                    ],
                    meditation_prompt="What connections am I not seeing between different areas of understanding?"
                )
                voids.append(void)

            # Find nodes with surprisingly few connections (potential missing links)
            # Compute degrees without calling .degree() to avoid type issues across NetworkX versions
            degrees = {
                node: int(self.nx_graph.in_degree(node)) + int(self.nx_graph.out_degree(node))
                for node in self.nx_graph
            }
            avg_degree = sum(degrees.values()) / len(degrees) if degrees else 0

            for node, degree in degrees.items():
                if degree < avg_degree * 0.5 and avg_degree > 2:  # Significantly under-connected
                    void = KnowledgeVoid(
                        void_type=VoidType.STRUCTURAL,
                        location=f"Under-connected concept: {node}",
                        severity=0.6,
                        indicators=["low_connectivity"],
                        potential_content=[
                            f"How does {node} relate to other concepts?",
                            f"What connections to {node} might be missing?",
                            f"Is {node} more important than it appears?"
                        ],
                        meditation_prompt=f"What am I not seeing about how {node} connects to my understanding?"
                    )
                    voids.append(void)

        except Exception as e:
            logger.warning(f"Error in structural analysis: {e}")

        return voids


class ContemplativeIgnoranceMapper:
    """
    Main class integrating void detection with Buddhist contemplative principles
    """

    def __init__(self):
        self.void_detector = VoidDetector()
        self.graph_builder = PersonalKnowledgeGraphBuilder()
        self.meditation_guidance = {
            VoidType.TEMPORAL: "Contemplate the impermanent nature of knowledge. What changes?",
            VoidType.ERROR_BIAS: "Notice where attachment to views creates suffering. What am I clinging to?",
            VoidType.CAUSAL: "Observe the web of conditions. What interdependencies am I missing?",
            VoidType.STRUCTURAL: "See the emptiness of separate, independent existence. What connections exist?"
        }

    def map_ignorance(self, query_analysis, metacognitive_analysis) -> Dict[str, Any]:
        """
        Generate comprehensive ignorance map for query and reasoning process
        """
        # Update personal knowledge graph
        self.graph_builder.update_graph(query_analysis, metacognitive_analysis)

        # Detect various types of voids
        assumption_voids = self.void_detector.detect_assumption_voids(query_analysis)
        causal_voids = self.void_detector.detect_causal_voids(query_analysis)
        temporal_voids = self.void_detector.detect_temporal_voids(query_analysis)
        perspective_voids = self.void_detector.detect_perspective_voids(query_analysis)
        structural_voids = self.graph_builder.detect_structural_holes()

        # Combine all voids
        all_voids = assumption_voids + causal_voids + temporal_voids + perspective_voids + structural_voids

        # Sort by severity
        all_voids.sort(key=lambda v: v.severity, reverse=True)

        # Generate contemplative guidance
        contemplative_recommendations = []
        for void in all_voids[:3]:  # Top 3 most significant voids
            guidance = self.meditation_guidance.get(void.void_type, "Contemplate what is not seen.")
            contemplative_recommendations.append({
                "void_type": void.void_type.value,
                "meditation_prompt": void.meditation_prompt,
                "general_guidance": guidance,
                "specific_inquiry": void.potential_content
            })

        # Create ignorance map visualization data
        ignorance_map = {
            "total_voids_detected": len(all_voids),
            "void_distribution": {
                void_type.value: len([v for v in all_voids if v.void_type == void_type])
                for void_type in VoidType
            },
            "high_priority_voids": [
                {
                    "type": v.void_type.value,
                    "location": v.location,
                    "severity": v.severity,
                    "indicators": v.indicators,
                    "potential_content": v.potential_content
                }
                for v in all_voids[:5]
            ],
            "knowledge_graph_stats": {
                "total_concepts": len(self.graph_builder.graph.concepts),
                "total_relationships": sum(len(rels) for rels in self.graph_builder.graph.relationships.values()),
                "graph_connectivity": len(list(nx.connected_components(self.graph_builder.nx_graph.to_undirected())))
            },
            "contemplative_guidance": contemplative_recommendations
        }

        return {
            "ignorance_map": ignorance_map,
            "detected_voids": all_voids,
            "personal_knowledge_graph": self.graph_builder.graph
        }

    def generate_learning_pathways(self, ignorance_map: Dict[str, Any]) -> List[str]:
        """Generate personalized learning recommendations based on detected voids"""
        recommendations = []

        for void_data in ignorance_map["high_priority_voids"]:
            if void_data["severity"] > 0.6:
                recommendations.extend([
                    f"Explore: {content}" for content in void_data["potential_content"]
                ])

        return recommendations[:5]  # Top 5 recommendations


def integrate_with_buddhist_engine():
    """
    Integration function to be called from main Buddhist Logic Engine
    """
    return ContemplativeIgnoranceMapper()


if __name__ == "__main__":
    # Example usage
    from core import BuddhistLogicEngine

    engine = BuddhistLogicEngine()
    ignorance_mapper = ContemplativeIgnoranceMapper()

    test_query = "All politicians are corrupt because they only care about money. This is obviously true since we see it everywhere in the news."

    # Process through Buddhist Logic Engine
    result = engine.process_query(test_query)

    # Apply ignorance mapping
    ignorance_analysis = ignorance_mapper.map_ignorance(
        result['query_analysis'],
        result['metacognitive_analysis']
    )

    print("\n" + "="*60)
    print("CONTEMPLATIVE IGNORANCE MAPPING ANALYSIS")
    print("="*60)

    print(f"\nQuery: {test_query}")

    print("\nIgnorance Map Overview:")
    ignorance_map = ignorance_analysis['ignorance_map']
    print(f"  Total voids detected: {ignorance_map['total_voids_detected']}")
    print(f"  Void distribution: {ignorance_map['void_distribution']}")

    print("\nHigh Priority Voids:")
    for void in ignorance_map['high_priority_voids']:
        print(f"  - {void['type']}: {void['location']} (severity: {void['severity']:.2f})")
        print(f"    Indicators: {void['indicators']}")
        print(f"    Potential explorations: {void['potential_content']}")
        print()

    print("\nContemplative Guidance:")
    for guidance in ignorance_map['contemplative_guidance']:
        print(f"  - {guidance['void_type']}")
        print(f"    Question: {guidance['meditation_prompt']}")
        print(f"    Practice: {guidance['general_guidance']}")
        print()

    learning_paths = ignorance_mapper.generate_learning_pathways(ignorance_map)
    print("Learning Pathway Recommendations:")
    for path in learning_paths:
        print(f"  - {path}")
