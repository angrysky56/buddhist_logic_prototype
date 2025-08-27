#!/usr/bin/env python3
"""
Minimal Working Demo - Contemplative Ignorance Mapping
Demonstrates the core concept without heavy dependencies
"""

import sys
import os

# Simple mockup classes to demonstrate the concept without PyTorch
class SimpleBuddhistLogic:
    def __init__(self):
        self.bias_patterns = {
            "false_certainty": ["always", "never", "all", "none", "obviously", "clearly"],
            "loaded_language": ["terrible", "amazing", "shocking", "outrageous"],
            "universal_claims": ["everyone", "people", "humans", "all"]
        }
    
    def detect_biases(self, text: str) -> dict[str, float]:
        """Simple bias detection"""
        text_lower = text.lower()
        scores = {}
        
        for bias_type, patterns in self.bias_patterns.items():
            matches = sum(1 for pattern in patterns if pattern in text_lower)
            scores[bias_type] = min(matches / len(patterns), 1.0)
        
        return scores
    
    def analyze_query(self, query: str) -> dict:
        """Simple three-layer analysis"""
        biases = self.detect_biases(query)
        
        # Mock Buddhist analysis
        emotional_loading = sum(biases.values()) / len(biases)
        certainty_level = biases.get('false_certainty', 0)
        universality = biases.get('universal_claims', 0)
        
        return {
            'biases': biases,
            'emotional_loading': emotional_loading,
            'certainty_level': certainty_level,
            'universality': universality,
            'confidence': max(0.1, 0.8 - emotional_loading - certainty_level)
        }

class SimpleIgnoranceMapper:
    def __init__(self):
        self.void_types = {
            'assumption': "What am I taking for granted?",
            'causal': "What evidence supports this connection?", 
            'temporal': "How might this change over time?",
            'perspective': "What viewpoints am I missing?"
        }
    
    def detect_voids(self, query: str, analysis: dict) -> list[dict]:
        """Detect knowledge voids in reasoning"""
        voids = []
        
        # Check for assumption voids
        if analysis['certainty_level'] > 0.3:
            voids.append({
                'type': 'assumption',
                'severity': analysis['certainty_level'],
                'description': 'High certainty language suggests unexamined assumptions',
                'meditation_prompt': self.void_types['assumption']
            })
        
        # Check for causal voids  
        if 'because' in query.lower() or 'therefore' in query.lower():
            voids.append({
                'type': 'causal', 
                'severity': 0.6,
                'description': 'Causal claim without adequate supporting evidence',
                'meditation_prompt': self.void_types['causal']
            })
        
        # Check for perspective voids
        if analysis['universality'] > 0.2:
            voids.append({
                'type': 'perspective',
                'severity': analysis['universality'], 
                'description': 'Universal claims may miss alternative perspectives',
                'meditation_prompt': self.void_types['perspective']
            })
        
        return sorted(voids, key=lambda x: x['severity'], reverse=True)
    
    def generate_guidance(self, voids: list[dict]) -> dict:
        """Generate contemplative guidance"""
        if not voids:
            return {'message': 'No significant voids detected. Awareness is clear!'}
        
        top_void = voids[0]
        
        return {
            'primary_void': top_void['type'],
            'meditation_prompt': top_void['meditation_prompt'],
            'contemplative_guidance': f"Notice the {top_void['type']} pattern. {top_void['description']}",
            'learning_path': f"Explore: {top_void['description'].lower()}",
            'all_voids': len(voids)
        }

def run_demo():
    print("="*80)
    print("🧠🕳️  CONTEMPLATIVE IGNORANCE MAPPING - MINIMAL DEMO")
    print("="*80)
    print("Integration of Buddhist Logic + Framework for Ignorance Mapping")
    print("Functional prototype demonstrating void detection in reasoning")
    print()
    
    # Test queries with different ignorance patterns
    test_queries = [
        "All politicians are corrupt because they only care about money.",
        "Meditation obviously makes everyone happier and solves all problems.",
        "Recent AI developments prove that AGI will definitely arrive soon.", 
        "People are naturally selfish, which explains why cooperation never works."
    ]
    
    # Initialize systems
    buddhist_logic = SimpleBuddhistLogic()
    ignorance_mapper = SimpleIgnoranceMapper()
    
    for i, query in enumerate(test_queries, 1):
        print(f"📝 Test Query {i}:")
        print(f"   {query}")
        print()
        
        # Buddhist Logic Analysis (Layer 1-3)
        analysis = buddhist_logic.analyze_query(query)
        print("🧠 Buddhist Logic Analysis:")
        print(f"   • Bias patterns: {[k for k, v in analysis['biases'].items() if v > 0.1]}")
        print(f"   • Emotional loading: {analysis['emotional_loading']:.2f}")
        print(f"   • Certainty level: {analysis['certainty_level']:.2f}")
        print(f"   • Confidence: {analysis['confidence']:.2f}")
        print()
        
        # Ignorance Mapping Analysis
        voids = ignorance_mapper.detect_voids(query, analysis)
        guidance = ignorance_mapper.generate_guidance(voids)
        
        print("🕳️  Ignorance Mapping Analysis:")
        if voids:
            print(f"   • {len(voids)} knowledge voids detected")
            for void in voids[:2]:  # Show top 2 voids
                print(f"     - {void['type'].upper()}: {void['description']} (severity: {void['severity']:.2f})")
        else:
            print("   • No significant voids detected")
        print()
        
        print("🧘 Contemplative Guidance:")
        print(f"   • Question: {guidance.get('meditation_prompt', 'What am I not seeing?')}")
        print(f"   • Guidance: {guidance.get('contemplative_guidance', 'Maintain clear awareness')}")
        print(f"   • Learning: {guidance.get('learning_path', 'Continue investigation')}")
        
        print("\n" + "─"*80 + "\n")
    
    print("✨ INTEGRATION VALUE DEMONSTRATED:")
    print("   • Buddhist awareness detects bias patterns and emotional reactivity")
    print("   • Ignorance mapping identifies specific knowledge gaps and assumptions")  
    print("   • Combined system transforms criticism into contemplative inquiry")
    print("   • Provides both metacognitive awareness AND practical learning paths")
    print()
    
    print("🚀 NEXT STEPS:")
    print("   • Set up virtual environment: python3 -m venv venv && source venv/bin/activate")
    print("   • Install dependencies: pip install -r requirements.txt")
    print("   • Run full system: python src/core.py")
    print("   • Explore integration: python examples/ignorance_mapping_demo.py")

if __name__ == "__main__":
    run_demo()
