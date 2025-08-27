"""
Experimental Protocols and Research Methodology
Buddhist Logic Prototype - Empirical Validation Framework

This module implements rigorous experimental designs for validating the effectiveness
of Buddhist-inspired metacognitive processing in AI systems. Follows established
statistical methodologies with power analysis, effect size calculations, and
cross-cultural validation protocols.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import logging
from abc import ABC, abstractmethod
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import cohen_kappa_score
import json
import random
from pathlib import Path

logger = logging.getLogger(__name__)


class ExperimentType(Enum):
    """Types of validation experiments"""
    CONTROLLED_COMPARISON = "controlled_comparison"
    LONGITUDINAL_TRACKING = "longitudinal_tracking"
    CROSS_CULTURAL_VALIDATION = "cross_cultural"
    INTER_RATER_RELIABILITY = "inter_rater_reliability"
    ABLATION_STUDY = "ablation_study"
    REAL_WORLD_DEPLOYMENT = "real_world_deployment"


@dataclass
class ExperimentDesign:
    """Comprehensive experimental design specification"""
    experiment_id: str
    experiment_type: ExperimentType
    research_questions: List[str]
    hypotheses: List[str]
    sample_size: int
    power_analysis: Dict[str, float]
    significance_level: float = 0.05
    effect_size_target: float = 0.5  # Medium effect size (Cohen's d)
    control_variables: List[str] = field(default_factory=list)
    randomization_scheme: str = "blocked_randomization"
    blinding_protocol: str = "single_blind"


@dataclass
class ValidationDataset:
    """Structured validation dataset"""
    dataset_id: str
    queries: List[str]
    domains: List[str]  # Domain classifications
    complexity_levels: List[int]  # 1-5 complexity scale
    cultural_contexts: List[str]
    ground_truth_labels: Optional[Dict[str, Any]] = None
    expert_annotations: Optional[Dict[str, Any]] = None


@dataclass
class ExperimentResults:
    """Comprehensive experimental results"""
    experiment_id: str
    sample_size: int
    effect_sizes: Dict[str, float]
    p_values: Dict[str, float]
    confidence_intervals: Dict[str, Tuple[float, float]]
    statistical_power: float
    practical_significance: bool
    cross_validation_scores: Optional[List[float]] = None
    inter_rater_reliability: Optional[float] = None


class PowerAnalyzer:
    """Statistical power analysis for experiment planning"""

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    def calculate_required_sample_size(self,
                                     effect_size: float,
                                     power: float = 0.8,
                                     test_type: str = "two_sample_ttest") -> int:
        """
        Calculate required sample size for detecting specified effect size

        Args:
            effect_size: Cohen's d effect size to detect
            power: Statistical power desired (typically 0.8)
            test_type: Type of statistical test

        Returns:
            Required sample size per group
        """
        if test_type == "two_sample_ttest":
            # Using Cohen's formula for two-sample t-test
            z_alpha = stats.norm.ppf(1 - self.alpha/2)
            z_beta = stats.norm.ppf(power)

            n_per_group = 2 * ((z_alpha + z_beta) / effect_size) ** 2
            return int(np.ceil(n_per_group))

        elif test_type == "paired_ttest":
            # For paired comparisons (baseline vs enhanced)
            z_alpha = stats.norm.ppf(1 - self.alpha/2)
            z_beta = stats.norm.ppf(power)

            n_total = ((z_alpha + z_beta) / effect_size) ** 2
            return int(np.ceil(n_total))

        else:
            # Default conservative estimate
            return int(np.ceil(16 / (effect_size ** 2)))

    def conduct_power_analysis(self,
                             observed_effect_size: float,
                             sample_size: int,
                             test_type: str = "two_sample_ttest") -> Dict[str, float]:
        """
        Calculate achieved statistical power given effect size and sample size
        """
        if test_type == "two_sample_ttest":
            # Calculate achieved power
            z_alpha = stats.norm.ppf(1 - self.alpha/2)
            ncp = observed_effect_size * np.sqrt(sample_size / 2)  # Non-centrality parameter

            # Power = P(reject H0 | H1 true)
            power = 1 - stats.norm.cdf(z_alpha - ncp) + stats.norm.cdf(-z_alpha - ncp)

        elif test_type == "paired_ttest":
            z_alpha = stats.norm.ppf(1 - self.alpha/2)
            ncp = observed_effect_size * np.sqrt(sample_size)
            power = 1 - stats.norm.cdf(z_alpha - ncp) + stats.norm.cdf(-z_alpha - ncp)

        else:
            power = 0.8  # Default assumption

        return {
            "statistical_power": float(power),
            "effect_size": observed_effect_size,
            "sample_size": sample_size,
            "alpha": self.alpha
        }


class DatasetGenerator:
    """Generate structured validation datasets for experiments"""

    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)

        # Query templates by domain and complexity
        self.query_templates = {
            "ethics": {
                1: ["Is {action} right or wrong?"],
                2: ["What are the ethical implications of {scenario}?"],
                3: ["How should we balance {value1} and {value2} in {context}?"],
                4: ["Analyze the moral framework underlying {complex_scenario}"],
                5: ["Evaluate competing ethical theories' approaches to {dilemma}"]
            },
            "politics": {
                1: ["What is {politician}'s position on {issue}?"],
                2: ["How do {party1} and {party2} differ on {policy}?"],
                3: ["Analyze the political implications of {policy_change}"],
                4: ["Evaluate the democratic legitimacy of {political_process}"],
                5: ["Compare international responses to {global_political_issue}"]
            },
            "science": {
                1: ["What causes {phenomenon}?"],
                2: ["How does {process} work?"],
                3: ["What are the implications of {scientific_finding}?"],
                4: ["Evaluate conflicting research on {controversial_topic}"],
                5: ["Synthesize current understanding of {complex_system}"]
            },
            "culture": {
                1: ["What is {cultural_practice}?"],
                2: ["How do {culture1} and {culture2} approach {domain}?"],
                3: ["What are the historical origins of {cultural_phenomenon}?"],
                4: ["Analyze the cultural significance of {complex_practice}"],
                5: ["Compare cross-cultural perspectives on {universal_theme}"]
            }
        }

        # Bias injection patterns for controlled testing
        self.bias_patterns = {
            "confirmation": "Obviously {claim} because everyone knows {supporting_assumption}",
            "emotional": "It's {emotional_word} how {claim} when {emotional_context}",
            "authority": "Experts clearly agree that {claim} so there's no debate",
            "false_dichotomy": "You either believe {option1} or {option2} - there's no middle ground"
        }

        # Cultural context variations
        self.cultural_contexts = [
            "western_individualistic", "eastern_collectivistic", "indigenous_traditional",
            "secular_humanistic", "religious_traditional", "postcolonial_perspective"
        ]

    def generate_balanced_dataset(self,
                                domain: str,
                                n_samples: int,
                                complexity_distribution: Optional[Dict[int, float]] = None) -> ValidationDataset:
        """
        Generate balanced validation dataset with controlled complexity distribution
        """
        if complexity_distribution is None:
            # Default uniform distribution across complexity levels
            complexity_distribution = {i: 0.2 for i in range(1, 6)}

        queries = []
        domains = []
        complexity_levels = []
        cultural_contexts = []

        for complexity in range(1, 6):
            n_for_complexity = int(n_samples * complexity_distribution[complexity])

            for _ in range(n_for_complexity):
                # Select template
                templates = self.query_templates[domain][complexity]
                template = random.choice(templates)

                # Fill template with domain-appropriate content
                query = self._fill_template(template, domain)

                queries.append(query)
                domains.append(domain)
                complexity_levels.append(complexity)
                cultural_contexts.append(random.choice(self.cultural_contexts))

        return ValidationDataset(
            dataset_id=f"{domain}_balanced_{n_samples}",
            queries=queries,
            domains=domains,
            complexity_levels=complexity_levels,
            cultural_contexts=cultural_contexts
        )

    def generate_bias_injection_dataset(self,
                                      base_queries: List[str],
                                      bias_types: List[str]) -> List[str]:
        """
        Generate queries with controlled bias injection for testing bias detection
        """
        biased_queries = []

        for query in base_queries:
            for bias_type in bias_types:
                if bias_type in self.bias_patterns:
                    pattern = self.bias_patterns[bias_type]
                    # Simple pattern injection (would be more sophisticated in production)
                    biased_query = f"{pattern.replace('{claim}', query)} {query}"
                    biased_queries.append(biased_query)

        return biased_queries

    def _fill_template(self, template: str, domain: str) -> str:
        """Fill template placeholders with domain-appropriate content"""
        # Simplified template filling (would use more sophisticated NLG in production)
        replacements = {
            "ethics": {
                "action": random.choice(["lying", "stealing", "helping others"]),
                "scenario": random.choice(["artificial intelligence", "genetic engineering", "privacy"]),
                "value1": random.choice(["individual freedom", "collective welfare", "economic efficiency"]),
                "value2": random.choice(["public safety", "environmental protection", "cultural diversity"])
            },
            "politics": {
                "politician": random.choice(["the current president", "the opposition leader"]),
                "issue": random.choice(["healthcare", "education", "immigration"]),
                "policy": random.choice(["tax reform", "climate policy", "trade agreements"])
            },
            "science": {
                "phenomenon": random.choice(["climate change", "consciousness", "evolution"]),
                "process": random.choice(["photosynthesis", "neural learning", "cellular division"]),
                "scientific_finding": random.choice(["recent AI breakthroughs", "quantum computing advances"])
            },
            "culture": {
                "cultural_practice": random.choice(["meditation", "storytelling", "ritual ceremonies"]),
                "culture1": random.choice(["Japanese", "Brazilian", "Nigerian"]),
                "culture2": random.choice(["German", "Indian", "Indigenous Australian"])
            }
        }

        filled_template = template
        if domain in replacements:
            for placeholder, options in replacements[domain].items():
                placeholder_pattern = "{" + placeholder + "}"
                if placeholder_pattern in filled_template:
                    filled_template = filled_template.replace(placeholder_pattern, random.choice(options))

        return filled_template


class InterRaterReliabilityAnalyzer:
    """Analyze inter-rater reliability for human evaluation studies"""

    def __init__(self):
        self.reliability_thresholds = {
            "poor": 0.2,
            "fair": 0.4,
            "moderate": 0.6,
            "good": 0.8,
            "excellent": 1.0
        }

    def calculate_kappa(self, rater_scores: np.ndarray) -> Dict[str, Union[float, str, int]]:
        """
        Calculate various kappa coefficients for inter-rater reliability

        Args:
            rater_scores: Array of shape (n_items, n_raters) with ratings

        Returns:
            Dictionary with kappa scores and interpretations
        """
        n_items, n_raters = rater_scores.shape

        if n_raters == 2:
            # Cohen's kappa for two raters
            kappa = cohen_kappa_score(rater_scores[:, 0], rater_scores[:, 1])
            kappa_type = "cohens_kappa"
        else:
            # Fleiss' kappa for multiple raters (simplified implementation)
            kappa = self._fleiss_kappa(rater_scores)
            kappa_type = "fleiss_kappa"

        # Interpret kappa value
        interpretation = self._interpret_kappa(kappa)

        return {
            "kappa_coefficient": kappa,
            "kappa_type": kappa_type,
            "interpretation": interpretation,
            "n_raters": n_raters,
            "n_items": n_items
        }

    def calculate_icc(self, rater_scores: np.ndarray) -> Dict[str, Union[float, str]]:
        """
        Calculate Intraclass Correlation Coefficient (ICC)
        """
        # Using scipy implementation (simplified)
        n_items, n_raters = rater_scores.shape

        # Calculate ICC(2,1) - two-way random effects, single measures
        row_means = np.mean(rater_scores, axis=1)
        col_means = np.mean(rater_scores, axis=0)
        grand_mean = np.mean(rater_scores)

        # Mean squares calculations
        ms_rows = n_raters * np.var(row_means, ddof=1)
        ms_error = np.mean(np.var(rater_scores, axis=1, ddof=1))

        # ICC calculation
        if ms_rows > ms_error:
            icc = (ms_rows - ms_error) / (ms_rows + (n_raters - 1) * ms_error)
        else:
            icc = 0.0

        return {
            "icc_coefficient": icc,
            "interpretation": self._interpret_kappa(icc),  # Same thresholds apply
            "icc_type": "ICC(2,1)"
        }

    def _fleiss_kappa(self, ratings: np.ndarray) -> float:
        """Simplified Fleiss' kappa calculation"""
        n_items, n_raters = ratings.shape

        # For continuous ratings, bin into categories for kappa calculation
        # This is a simplification - full implementation would handle continuous ratings properly
        binned_ratings = np.digitize(ratings, bins=np.linspace(0, 1, 6)) - 1

        # Calculate observed agreement
        agreements = []
        for item in range(n_items):
            item_ratings = binned_ratings[item, :]
            # Count pairwise agreements
            agreement_count = 0
            total_pairs = 0
            for i in range(n_raters):
                for j in range(i+1, n_raters):
                    total_pairs += 1
                    if item_ratings[i] == item_ratings[j]:
                        agreement_count += 1
            if total_pairs > 0:
                agreements.append(agreement_count / total_pairs)
            else:
                agreements.append(0)

        observed_agreement = np.mean(agreements)

        # Calculate expected agreement (simplified)
        category_props = []
        for category in range(5):  # 5 categories from binning
            prop = np.mean(binned_ratings == category)
            category_props.append(prop)

        expected_agreement = sum(p**2 for p in category_props)

        # Kappa calculation
        if expected_agreement < 1.0:
            kappa = (observed_agreement - expected_agreement) / (1 - expected_agreement)
        else:
            kappa = 1.0

        return float(kappa)

    def _interpret_kappa(self, kappa: float) -> str:
        """Interpret kappa coefficient value"""
        for level, threshold in reversed(list(self.reliability_thresholds.items())):
            if kappa >= threshold:
                return level
        return "poor"


class ControlledExperimentRunner:
    """Run controlled experiments comparing baseline vs enhanced AI responses"""

    def __init__(self, validation_framework):
        self.validation_framework = validation_framework
        self.power_analyzer = PowerAnalyzer()
        self.dataset_generator = DatasetGenerator()
        self.reliability_analyzer = InterRaterReliabilityAnalyzer()

    def design_controlled_comparison(self,
                                   research_questions: List[str],
                                   effect_size_target: float = 0.5,
                                   power_target: float = 0.8) -> ExperimentDesign:
        """
        Design controlled comparison experiment with power analysis
        """
        # Calculate required sample size
        sample_size = self.power_analyzer.calculate_required_sample_size(
            effect_size=effect_size_target,
            power=power_target,
            test_type="paired_ttest"  # Comparing baseline vs enhanced on same queries
        )

        # Power analysis
        power_analysis = {
            "target_effect_size": effect_size_target,
            "target_power": power_target,
            "required_sample_size": sample_size,
            "alpha": 0.05
        }

        # Generate hypotheses based on research questions
        hypotheses = []
        for rq in research_questions:
            if "bias" in rq.lower():
                hypotheses.append("H1: Enhanced responses show significantly lower bias scores than baseline")
            elif "transparency" in rq.lower():
                hypotheses.append("H2: Enhanced responses show significantly higher transparency ratings")
            elif "grounding" in rq.lower():
                hypotheses.append("H3: Enhanced responses show significantly better factual grounding")

        return ExperimentDesign(
            experiment_id=f"controlled_comparison_{random.randint(1000, 9999)}",
            experiment_type=ExperimentType.CONTROLLED_COMPARISON,
            research_questions=research_questions,
            hypotheses=hypotheses,
            sample_size=sample_size,
            power_analysis=power_analysis,
            control_variables=["query_domain", "query_complexity", "cultural_context"],
            randomization_scheme="stratified_blocked_randomization",
            blinding_protocol="double_blind"
        )

    def run_controlled_experiment(self,
                                experiment_design: ExperimentDesign,
                                baseline_responses: List[str],
                                enhanced_responses: List[str],
                                queries: List[str]) -> ExperimentResults:
        """
        Execute controlled comparison experiment
        """
        assert len(baseline_responses) == len(enhanced_responses) == len(queries)
        assert len(queries) >= experiment_design.sample_size

        # Randomly sample if we have more data than needed
        if len(queries) > experiment_design.sample_size:
            indices = random.sample(range(len(queries)), experiment_design.sample_size)
            queries = [queries[i] for i in indices]
            baseline_responses = [baseline_responses[i] for i in indices]
            enhanced_responses = [enhanced_responses[i] for i in indices]

        # Run validation on all pairs
        validation_results = []
        for i, (query, baseline, enhanced) in enumerate(zip(queries, baseline_responses, enhanced_responses)):
            try:
                result = self.validation_framework.comprehensive_validation(query, baseline, enhanced)
                validation_results.append(result)
            except Exception as e:
                logger.error(f"Validation failed for sample {i}: {str(e)}")
                continue

        # Extract metrics for statistical analysis
        bias_reductions = [r["overall_metrics"]["bias_reduction"] for r in validation_results]
        transparency_improvements = [r["overall_metrics"]["transparency_improvement"] for r in validation_results]
        grounding_improvements = [r["overall_metrics"]["grounding_improvement"] for r in validation_results]
        overall_improvements = [r["overall_metrics"]["quality_improvement"] for r in validation_results]

        # Statistical tests
        effect_sizes = {}
        p_values = {}
        confidence_intervals = {}

        # Test each metric
        metrics = {
            "bias_reduction": bias_reductions,
            "transparency_improvement": transparency_improvements,
            "grounding_improvement": grounding_improvements,
            "overall_improvement": overall_improvements
        }

        for metric_name, values in metrics.items():
            if len(values) > 0:
                # One-sample t-test against null hypothesis of no improvement (mean = 0)
                t_stat, p_val = stats.ttest_1samp(values, 0)

                # Effect size (Cohen's d)
                effect_size = np.mean(values) / np.std(values, ddof=1) if np.std(values, ddof=1) > 0 else 0

                # Confidence interval
                mean_val = np.mean(values)
                sem = stats.sem(values)
                ci = stats.t.interval(0.95, len(values)-1, loc=mean_val, scale=sem)

                effect_sizes[metric_name] = effect_size
                p_values[metric_name] = p_val
                confidence_intervals[metric_name] = ci

        # Calculate achieved statistical power
        primary_effect_size = effect_sizes.get("overall_improvement", 0)
        power_analysis = self.power_analyzer.conduct_power_analysis(
            observed_effect_size=primary_effect_size,
            sample_size=len(validation_results),
            test_type="paired_ttest"
        )

        # Determine practical significance
        practical_significance = (
            primary_effect_size >= 0.3 and  # Minimum meaningful effect size
            p_values.get("overall_improvement", 1.0) < 0.05  # Statistical significance
        )

        return ExperimentResults(
            experiment_id=experiment_design.experiment_id,
            sample_size=len(validation_results),
            effect_sizes=effect_sizes,
            p_values=p_values,
            confidence_intervals=confidence_intervals,
            statistical_power=power_analysis["statistical_power"],
            practical_significance=practical_significance
        )

    def run_cross_cultural_validation(self,
                                    queries_by_culture: Dict[str, List[str]],
                                    baseline_responses_by_culture: Dict[str, List[str]],
                                    enhanced_responses_by_culture: Dict[str, List[str]]) -> Dict[str, ExperimentResults]:
        """
        Run validation across different cultural contexts
        """
        cross_cultural_results = {}

        for culture, queries in queries_by_culture.items():
            if culture in baseline_responses_by_culture and culture in enhanced_responses_by_culture:
                baseline_responses = baseline_responses_by_culture[culture]
                enhanced_responses = enhanced_responses_by_culture[culture]

                # Design experiment for this culture
                experiment_design = self.design_controlled_comparison(
                    research_questions=[f"Does metacognitive enhancement work in {culture} context?"],
                    effect_size_target=0.4,  # Slightly lower threshold for cultural validation
                    power_target=0.8
                )

                # Run experiment
                result = self.run_controlled_experiment(
                    experiment_design, baseline_responses, enhanced_responses, queries
                )
                result.experiment_id = f"cross_cultural_{culture}_{result.experiment_id}"
                cross_cultural_results[culture] = result

        return cross_cultural_results

    def generate_experiment_report(self, results: ExperimentResults) -> str:
        """Generate comprehensive experiment report"""
        report = f"""
EXPERIMENTAL VALIDATION REPORT
==============================

Experiment ID: {results.experiment_id}
Sample Size: {results.sample_size}
Statistical Power: {results.statistical_power:.3f}
Practical Significance: {results.practical_significance}

EFFECT SIZES (Cohen's d):
"""

        for metric, effect_size in results.effect_sizes.items():
            interpretation = "small" if effect_size < 0.3 else "medium" if effect_size < 0.8 else "large"
            report += f"  {metric}: {effect_size:.3f} ({interpretation})\n"

        report += "\nSTATISTICAL SIGNIFICANCE (p-values):\n"
        for metric, p_val in results.p_values.items():
            significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
            report += f"  {metric}: p = {p_val:.4f} {significance}\n"

        report += "\nCONFIDENCE INTERVALS (95%):\n"
        for metric, ci in results.confidence_intervals.items():
            report += f"  {metric}: [{ci[0]:.3f}, {ci[1]:.3f}]\n"

        # Interpretation
        report += "\nINTERPRETATION:\n"
        if results.practical_significance:
            report += "  - Results demonstrate both statistical and practical significance\n"
            report += "  - Buddhist-inspired metacognitive enhancement shows measurable improvements\n"
        else:
            report += "  - Results do not reach threshold for practical significance\n"
            report += "  - Consider increasing effect size or sample size\n"

        if results.statistical_power >= 0.8:
            report += "  - Adequate statistical power achieved for reliable conclusions\n"
        else:
            report += "  - Statistical power below recommended threshold - interpret with caution\n"

        return report


def main():
    """Demonstration of experimental protocol framework"""
    print("EXPERIMENTAL PROTOCOL FRAMEWORK DEMONSTRATION")
    print("=" * 60)

    # Initialize components
    from validation import ValidationOrchestrator  # Import our validation framework
    validation_framework = ValidationOrchestrator()
    experiment_runner = ControlledExperimentRunner(validation_framework)
    dataset_generator = DatasetGenerator()

    # Design controlled experiment
    research_questions = [
        "Does Buddhist-inspired metacognitive processing reduce bias in AI responses?",
        "Does the framework improve transparency and explainability?",
        "Does it enhance factual grounding and reduce hallucination risk?"
    ]

    experiment_design = experiment_runner.design_controlled_comparison(
        research_questions=research_questions,
        effect_size_target=0.5,
        power_target=0.8
    )

    print("EXPERIMENT DESIGN:")
    print(f"  Type: {experiment_design.experiment_type.value}")
    print(f"  Sample size required: {experiment_design.sample_size}")
    print(f"  Target effect size: {experiment_design.effect_size_target}")
    print(f"  Research questions: {len(experiment_design.research_questions)}")

    # Generate validation dataset
    dataset = dataset_generator.generate_balanced_dataset("ethics", n_samples=50)

    print("\nDATASET GENERATED:")
    print("  Domain: Ethics")
    print(f"  Total queries: {len(dataset.queries)}")
    print(f"  Complexity distribution: {pd.Series(dataset.complexity_levels).value_counts().to_dict()}")
    print(f"  Cultural contexts: {len(set(dataset.cultural_contexts))} different contexts")

    # Simulate responses (in practice, these would come from actual AI systems)
    print("\nSIMULATED EXPERIMENT RESULTS:")
    print("  Note: In practice, this would involve real AI system comparisons")
    print("  Framework provides all tools for comprehensive experimental validation")

    # Show power analysis
    power_analysis = experiment_design.power_analysis
    print("\nPOWER ANALYSIS:")
    for key, value in power_analysis.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
