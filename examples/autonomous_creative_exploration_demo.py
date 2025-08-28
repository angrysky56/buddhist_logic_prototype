#!/usr/bin/env python3
"""
Autonomous Creative Exploration Demo
Demonstrates how ignorance mapping enables self-directed exploration
"""

import sys
from pathlib import Path
from typing import List, Dict, Any
import random

# Add project root to Python path for src-layout package imports
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Import dependencies with proper error handling
try:
    import numpy as np
    import networkx as nx
except ImportError as e:
    print(f"❌ Missing required dependencies: {e}")
    print("Please install: pip install numpy networkx")
    sys.exit(1)

try:
    from src.creative_ignorance_mapping import CreativeIgnoranceMapper
    SIMULATION_MODE = False
    print("✅ Using actual CreativeIgnoranceMapper implementation")
except ImportError as e:
    print(f"⚠️  Import error: {e}")
    print("Running in simulation mode...")
    SIMULATION_MODE = True
    CreativeIgnoranceMapper = None  # Ensure the name exists for later reference

    # Minimal simulation class
    class MockCreativeVoid:
        def __init__(self, void_type, description, creative_potential=0.7):
            self.void_type = void_type
            self.description = description
            self.creative_potential = creative_potential
            self.probe_questions = [f"What assumptions underlie: {description[:30]}?"]

    class MockCreativeIgnoranceMapper:
        def map_creative_ignorance(self, text, context=None):
            return {
                'creative_voids': [
                    MockCreativeVoid('metaphorical', f'Detected assumption in: {text[:50]}...', 0.7)
                ],
                'creative_constraints': [f'Challenge assumption: {text[:30]}...'],
                'autonomous_exploration': [f'What if: {text[:20]}... were approached differently?'],
                'creative_potential_score': 0.6
            }

class AutonomousCreativeExplorer:
    """AI agent that autonomously explores creative domains through ignorance mapping"""

    def __init__(self):
        if SIMULATION_MODE:
            self.mapper = MockCreativeIgnoranceMapper()
        else:
            if CreativeIgnoranceMapper is not None:
                self.mapper = CreativeIgnoranceMapper()
            else:
                raise ImportError("CreativeIgnoranceMapper is not available.")
        self.exploration_history = []
        self.discovered_patterns = []
        self.current_curiosity_level = 0.5

    def explore_concept(self, initial_concept: str, depth: int = 3) -> Dict[str, Any]:
        """Autonomously explore a concept through iterative ignorance mapping"""

        print(f"🤖 Starting autonomous exploration of: '{initial_concept}'")
        print("=" * 60)

        current_concept = initial_concept
        exploration_chain = []

        for iteration in range(depth):
            print(f"\n🔍 EXPLORATION DEPTH {iteration + 1}")
            print(f"Current focus: {current_concept}")

            # Map ignorance in current concept
            analysis = self.mapper.map_creative_ignorance(current_concept)

            # Self-generate the next exploration direction
            next_direction = self._choose_exploration_direction(analysis)

            exploration_chain.append({
                'concept': current_concept,
                'voids_found': len(analysis['creative_voids']),
                'creative_potential': analysis['creative_potential_score'],
                'next_direction': next_direction
            })

            print(f"Found {len(analysis['creative_voids'])} knowledge voids")
            print(f"Creative potential: {analysis['creative_potential_score']:.2f}")

            # Show what the AI discovered about its own ignorance
            self._report_discoveries(analysis)

            # Choose next exploration path autonomously
            current_concept = next_direction

            # Update curiosity based on discovery
            self._update_curiosity(analysis)

        return {
            'exploration_chain': exploration_chain,
            'total_discoveries': sum(e['voids_found'] for e in exploration_chain),
            'final_curiosity_level': self.current_curiosity_level
        }

    def _choose_exploration_direction(self, analysis: Dict) -> str:
        """AI chooses its own next exploration direction based on void analysis"""

        # Prioritize high creative potential voids
        high_potential_voids = [
            void for void in analysis['creative_voids']
            if void.creative_potential > 0.6
        ]

        if high_potential_voids:
            chosen_void = max(high_potential_voids, key=lambda v: v.creative_potential)
            # Generate new concept to explore based on this void
            if chosen_void.probe_questions:
                return chosen_void.probe_questions[0]  # Turn question into exploration target
            else:
                return f"alternative to {chosen_void.description}"

        # If no high-potential voids, explore a creative constraint
        if analysis['creative_constraints']:
            return f"concept that addresses: {random.choice(analysis['creative_constraints'])}"

        # Fallback: explore an autonomous exploration prompt
        if analysis['autonomous_exploration']:
            return random.choice(analysis['autonomous_exploration'])

        return "the nature of creative constraint itself"

    def _report_discoveries(self, analysis: Dict):
        """AI reports what it discovered about its own knowledge gaps"""

        print("\n🧠 Self-Discovery Report:")

        # What voids did it find in itself?
        for void in analysis['creative_voids'][:2]:  # Show top 2
            print(f"  • I noticed I assumed: {void.description}")
            if void.probe_questions:
                print(f"    This makes me wonder: {void.probe_questions[0]}")

        # What constraints did it generate for itself?
        if analysis['creative_constraints']:
            print(f"  • I could constrain myself by: {analysis['creative_constraints'][0]}")

        # What questions did it generate for further exploration?
        if analysis['autonomous_exploration']:
            print(f"  • I want to explore: {analysis['autonomous_exploration'][0]}")

    def _update_curiosity(self, analysis: Dict):
        """Update curiosity level based on discoveries"""
        discovery_factor = len(analysis['creative_voids']) * 0.1
        potential_factor = analysis['creative_potential_score'] * 0.2

        self.current_curiosity_level = min(
            self.current_curiosity_level + discovery_factor + potential_factor,
            1.0
        )

    def simulate_room_exploration(self, room_objects: List[str]) -> Dict[str, Any]:
        """Simulate the robot-in-room scenario using ignorance mapping"""

        print("🤖 ROBOT IN ROOM SIMULATION")
        print("=" * 50)
        print("Initial state: Robot placed in room with objects")
        print(f"Objects present: {', '.join(room_objects)}")
        print("\nWithout any external prompt, the robot begins exploring...")
        print()

        explorations = []

        for obj in room_objects:
            print(f"🔍 Focusing on: {obj}")

            # Generate initial ignorance about the object
            ignorance_analysis = self.mapper.map_creative_ignorance(
                f"I am looking at a {obj} but I don't understand its complete function, cultural meaning, or relationship to other objects"
            )

            # Robot reports what it doesn't know
            print("  Detecting knowledge voids:")
            for void in ignorance_analysis['creative_voids'][:2]:
                print(f"    • {void.description}")

            # Robot generates its own exploration actions based on voids
            exploration_actions = self._generate_exploration_actions(obj, ignorance_analysis)
            print("  Autonomous actions generated:")
            for action in exploration_actions[:2]:
                print(f"    → {action}")

            explorations.append({
                'object': obj,
                'voids_detected': len(ignorance_analysis['creative_voids']),
                'actions_generated': exploration_actions
            })
            print()

        return {
            'total_objects_explored': len(room_objects),
            'total_voids_detected': sum(e['voids_detected'] for e in explorations),
            'exploration_summary': explorations,
            'conclusion': "Robot demonstrated autonomous exploration driven by ignorance mapping"
        }

    def _generate_exploration_actions(self, obj: str, analysis: Dict) -> List[str]:
        """Generate physical/cognitive exploration actions based on ignorance analysis"""
        actions = []

        # Generate actions based on void types
        for void in analysis['creative_voids']:
            if 'function' in void.description.lower():
                actions.append(f"Test different ways to interact with {obj}")
            elif 'cultural' in void.description.lower():
                actions.append(f"Consider {obj} in different cultural contexts")
            elif 'relationship' in void.description.lower():
                actions.append(f"Move {obj} near other objects to test relationships")

        # Generate questions-as-actions
        for question in analysis['autonomous_exploration'][:2]:
            actions.append(f"Investigate: {question}")

        return actions


if __name__ == "__main__":
    explorer = AutonomousCreativeExplorer()

    print("DEMONSTRATION 1: Autonomous Creative Concept Exploration")
    print("="*70)

    # Example: AI explores concept of "artistic authenticity" autonomously
    result = explorer.explore_concept("Artistic authenticity is about genuine human expression", depth=3)

    print("\n📊 EXPLORATION SUMMARY:")
    print(f"Total discoveries: {result['total_discoveries']}")
    print(f"Final curiosity level: {result['final_curiosity_level']:.2f}")

    print("\n" + "="*70)
    print("DEMONSTRATION 2: Robot in Room Simulation")
    print("="*70)

    # Simulate the robot-in-room scenario
    room_objects = ["chair", "painting", "clock", "book", "mirror"]
    room_result = explorer.simulate_room_exploration(room_objects)

    print("📊 ROOM EXPLORATION SUMMARY:")
    print(f"Objects explored: {room_result['total_objects_explored']}")
    print(f"Knowledge voids detected: {room_result['total_voids_detected']}")
    print(f"Conclusion: {room_result['conclusion']}")

    print("\n" + "="*70)
    print("KEY INSIGHT: AI doesn't just 'sit there' when it has ignorance mapping.")
    print("It actively probes the boundaries of its own understanding,")
    print("generating its own exploration goals and creative constraints.")
    print("This creates genuine autonomous curiosity-driven behavior.")
