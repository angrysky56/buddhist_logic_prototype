"""
Demonstration of Contemplative Ignorance Mapping Integration
Shows how the new ignorance mapping capabilities work with existing Buddhist Logic Engine
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from core import BuddhistLogicEngine
from ignorance_mapping import ContemplativeIgnoranceMapper
import json


def run_comprehensive_analysis(query: str):
    """Run both Buddhist Logic analysis and Ignorance Mapping"""
    print("=" * 80)
    print("INTEGRATED BUDDHIST LOGIC + IGNORANCE MAPPING ANALYSIS")
    print("=" * 80)
    print(f"\nQuery: {query}")
    print()
    
    # Initialize systems
    engine = BuddhistLogicEngine()
    ignorance_mapper = ContemplativeIgnoranceMapper()
    
    # Process through Buddhist Logic Engine
    buddhist_result = engine.process_query(query)
    
    # Apply ignorance mapping
    ignorance_analysis = ignorance_mapper.map_ignorance(
        buddhist_result['query_analysis'],
        buddhist_result['metacognitive_analysis']
    )
    
    # Display Buddhist Logic Analysis
    print("🧠 BUDDHIST LOGIC ANALYSIS:")
    print("-" * 40)
    
    print("Layer 1 (Sati) - Bare Attention:")
    print(f"  • Bias patterns: {list(buddhist_result['query_analysis'].bias_patterns.keys())}")
    print(f"  • Emotional loading: {buddhist_result['query_analysis'].emotional_loading:.2f}")
    print(f"  • Logical fallacies: {buddhist_result['query_analysis'].logical_fallacies}")
    
    print("\nLayer 2 (Sampajañña) - Three Marks Analysis:")
    meta_analysis = buddhist_result['metacognitive_analysis']
    print(f"  • Bias amplification risk: {meta_analysis.bias_amplification_risk:.2f}")
    print(f"  • Perspective diversity: {meta_analysis.perspective_diversity}")
    print(f"  • Hallucination likelihood: {meta_analysis.hallucination_likelihood:.2f}")
    
    print("\nLayer 3 - Conditioned Response:")
    meta_state = buddhist_result['metacognitive_state']
    print(f"  • Confidence: {meta_state.confidence_calibration:.2f}")
    print(f"  • Epistemic uncertainty: {meta_state.uncertainty_levels['epistemic']:.2f}")
    print(f"  • Processing recommendations: {buddhist_result['processing_recommendations']}")
    
    # Display Ignorance Mapping Analysis
    print("\n🕳️  IGNORANCE MAPPING ANALYSIS:")
    print("-" * 40)
    
    ignorance_map = ignorance_analysis['ignorance_map']
    
    print(f"Ignorance Map Overview:")
    print(f"  • Total voids detected: {ignorance_map['total_voids_detected']}")
    print(f"  • Void distribution: {ignorance_map['void_distribution']}")
    print(f"  • Knowledge graph stats: {ignorance_map['knowledge_graph_stats']}")
    
    print(f"\nHigh Priority Knowledge Voids:")
    for i, void in enumerate(ignorance_map['high_priority_voids'], 1):
        print(f"  {i}. {void['type'].upper()}: {void['location']}")
        print(f"     Severity: {void['severity']:.2f}")
        print(f"     Indicators: {', '.join(void['indicators'])}")
        print(f"     Explorations: {'; '.join(void['potential_content'][:2])}")
        print()
    
    print(f"🧘 CONTEMPLATIVE GUIDANCE:")
    print("-" * 40)
    for guidance in ignorance_map['contemplative_guidance']:
        print(f"  {guidance['void_type'].upper()}:")
        print(f"    Question: {guidance['meditation_prompt']}")
        print(f"    Practice: {guidance['general_guidance']}")
        print()
    
    # Generate integrated recommendations
    learning_paths = ignorance_mapper.generate_learning_pathways(ignorance_map)
    print(f"📚 INTEGRATED LEARNING RECOMMENDATIONS:")
    print("-" * 40)
    for i, path in enumerate(learning_paths, 1):
        print(f"  {i}. {path}")
    
    return {
        'buddhist_analysis': buddhist_result,
        'ignorance_analysis': ignorance_analysis
    }


def demonstrate_progression():
    """Show how the system evolves understanding through multiple interactions"""
    print("\n" + "=" * 80)
    print("KNOWLEDGE GRAPH EVOLUTION DEMONSTRATION")
    print("=" * 80)
    
    ignorance_mapper = ContemplativeIgnoranceMapper()
    engine = BuddhistLogicEngine()
    
    queries = [
        "Politicians are corrupt because they seek power.",
        "But some politicians do good work for their communities.",
        "How can we evaluate political effectiveness objectively?",
        "What role does systemic corruption play in individual behavior?"
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\nInteraction {i}: {query}")
        
        # Process query
        result = engine.process_query(query)
        ignorance_analysis = ignorance_mapper.map_ignorance(
            result['query_analysis'],
            result['metacognitive_analysis']
        )
        
        # Show knowledge graph evolution
        stats = ignorance_analysis['ignorance_map']['knowledge_graph_stats']
        print(f"  Knowledge graph: {stats['total_concepts']} concepts, "
              f"{stats['total_relationships']} relationships")
        print(f"  Voids detected: {ignorance_analysis['ignorance_map']['total_voids_detected']}")
        print(f"  Top void: {ignorance_analysis['ignorance_map']['high_priority_voids'][0]['type'] if ignorance_analysis['ignorance_map']['high_priority_voids'] else 'None'}")


if __name__ == "__main__":
    # Test queries showing different types of ignorance patterns
    test_queries = [
        # Bias and assumption-heavy query
        "All politicians are corrupt because they only care about money. This is obviously true since we see it everywhere in the news.",
        
        # Causal reasoning with missing links
        "Meditation makes people happier, therefore everyone should meditate daily to solve mental health problems.",
        
        # Temporal knowledge claims
        "Recent AI developments prove that artificial general intelligence will arrive within 5 years.",
        
        # Universal claims missing perspectives
        "Humans are naturally competitive and selfish, which explains all social problems."
    ]
    
    for query in test_queries:
        result = run_comprehensive_analysis(query)
        print("\n" + "⌐" * 80 + "\n")
    
    # Show knowledge graph evolution
    demonstrate_progression()
