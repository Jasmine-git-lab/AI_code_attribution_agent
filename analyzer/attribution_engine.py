"""Transparent heuristic code attribution engine with optional ML integration hook.

IMPORTANT HONESTY STATEMENT:
- Determining whether final source code was written by an AI or a human CANNOT be
  done with 100% accuracy from static code alone.
- When no validated, real labelled dataset is provided, this module runs strictly
  in transparent heuristic mode and NEVER pretends to run a trained ML classifier.
- Heuristic scores reflect relative presence of coding-style signals, NOT proven
  authorship probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from analyzer.code_parser import ParsedFile
from analyzer.feature_extractor import FileFeatures
from utils.helpers import clamp


LABEL_HUMAN = "Likely Human-Written (Heuristic Estimate)"
LABEL_AI = "Likely AI-Generated (Heuristic Estimate)"
LABEL_ML_HUMAN = "Human-Likely (ML Estimate)"
LABEL_ML_AI = "AI-Likely (ML Estimate)"
LABEL_UNCERTAIN = "Uncertain / Inconclusive"

METHODOLOGY_DISCLAIMER = (
    "IMPORTANT LIMITATION: Static source code alone cannot prove whether code was written "
    "by an AI or a human. No validated labelled ML training dataset is bundled with this "
    "application, so heuristic classifications are transparent estimates based on "
    "observable style, documentation, structural, and statistical signals — NOT verified "
    "authorship measurements. High-discipline human engineers frequently produce code with "
    "AI-like uniformity, and AI-assisted code is often edited into human-like styles."
)

ML_METHODOLOGY_DISCLAIMER = (
    "IMPORTANT LIMITATION: The RandomForestClassifier was trained on individual Python code "
    "snippets from AggressiveBag/VKR_Dataset (competitive programming / Q&A solutions), whereas "
    "this application analyses complete, multi-file software projects. Differences in style, "
    "docstrings, architecture, and auto-formatters (Black/Ruff) cause domain shift. Model "
    "probabilities and code-line-weighted averages are statistical estimates — NOT guaranteed "
    "authorship percentages."
)


@dataclass
class AttributionSignal:
    """Single explainable signal contributing to file-level assessment."""

    category: str  # "ai_like" | "human_like" | "uncertain"
    feature: str
    observed_value: str
    weight: float
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "feature": self.feature,
            "observed_value": self.observed_value,
            "weight": round(self.weight, 2),
            "explanation": self.explanation,
        }


@dataclass
class FileAttribution:
    """Complete attribution assessment for a single Python file."""

    relative_path: str
    file_name: str
    classification: str
    confidence_level: str  # "None" | "Very Low" | "Low" | "Low–Moderate"
    confidence_reason: str
    ai_signal_score: float  # 0 to 100 (signal strength, NOT probability)
    human_signal_score: float  # 0 to 100 (signal strength, NOT probability)
    net_balance: float  # -100 (human signals dominate) to +100 (AI signals dominate)
    signals_human: list[AttributionSignal] = field(default_factory=list)
    signals_ai: list[AttributionSignal] = field(default_factory=list)
    signals_uncertain: list[AttributionSignal] = field(default_factory=list)
    explanation: str = ""
    analysis_status: str = "analyzed"  # "analyzed" | "syntax_error" | "read_error" | "too_small" | "ml_unavailable"
    error_message: Optional[str] = None
    methodology_mode: str = "heuristic_only"
    ai_probability: Optional[float] = None
    human_probability: Optional[float] = None
    model_confidence: Optional[float] = None
    model_version: Optional[str] = None
    ml_prediction: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "file_name": self.file_name,
            "classification": self.classification,
            "confidence_level": self.confidence_level,
            "confidence_reason": self.confidence_reason,
            "ai_signal_score": round(self.ai_signal_score, 1),
            "human_signal_score": round(self.human_signal_score, 1),
            "net_balance": round(self.net_balance, 1),
            "ai_probability": None if self.ai_probability is None else round(self.ai_probability, 4),
            "human_probability": None if self.human_probability is None else round(self.human_probability, 4),
            "model_confidence": None if self.model_confidence is None else round(self.model_confidence, 4),
            "model_version": self.model_version,
            "ml_prediction": self.ml_prediction,
            "signals_human": [s.to_dict() for s in self.signals_human],
            "signals_ai": [s.to_dict() for s in self.signals_ai],
            "signals_uncertain": [s.to_dict() for s in self.signals_uncertain],
            "explanation": self.explanation,
            "analysis_status": self.analysis_status,
            "error_message": self.error_message,
            "methodology_mode": self.methodology_mode,
        }


@dataclass
class ProjectAttribution:
    """Aggregated project-level attribution summary."""

    total_files: int
    analyzed_files: int
    too_small_files: int
    syntax_error_files: int
    read_error_files: int
    human_likely_files: int
    ai_likely_files: int
    uncertain_files: int
    total_lines: int
    total_code_lines: int
    total_blank_lines: int
    total_comment_lines: int
    total_docstring_lines: int
    total_functions: int
    total_classes: int
    mean_ai_signal_score: float
    mean_human_signal_score: float
    mean_net_balance: float
    overall_assessment: str
    overall_confidence: str
    summary_text: str
    methodology_mode: str = "heuristic_only"
    disclaimer: str = METHODOLOGY_DISCLAIMER
    weighted_ai_score: Optional[float] = None
    weighted_human_score: Optional[float] = None
    analyzed_code_lines: int = 0
    model_version: Optional[str] = None
    model_status: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_files": self.total_files,
            "analyzed_files": self.analyzed_files,
            "analyzed_code_lines": self.analyzed_code_lines,
            "too_small_files": self.too_small_files,
            "syntax_error_files": self.syntax_error_files,
            "read_error_files": self.read_error_files,
            "human_likely_files": self.human_likely_files,
            "ai_likely_files": self.ai_likely_files,
            "uncertain_files": self.uncertain_files,
            "total_lines": self.total_lines,
            "total_code_lines": self.total_code_lines,
            "total_blank_lines": self.total_blank_lines,
            "total_comment_lines": self.total_comment_lines,
            "total_docstring_lines": self.total_docstring_lines,
            "total_functions": self.total_functions,
            "total_classes": self.total_classes,
            "mean_ai_signal_score": round(self.mean_ai_signal_score, 1),
            "mean_human_signal_score": round(self.mean_human_signal_score, 1),
            "mean_net_balance": round(self.mean_net_balance, 1),
            "weighted_ai_score": None if self.weighted_ai_score is None else round(self.weighted_ai_score, 1),
            "weighted_human_score": None if self.weighted_human_score is None else round(self.weighted_human_score, 1),
            "overall_assessment": self.overall_assessment,
            "overall_confidence": self.overall_confidence,
            "summary_text": self.summary_text,
            "methodology_mode": self.methodology_mode,
            "model_version": self.model_version,
            "model_status": self.model_status,
            "disclaimer": self.disclaimer,
        }


class AttributionEngine:
    """Balanced, explainable heuristic attribution engine.

    Design principles:
    - Does NOT assume clean code == AI-generated.
    - Does NOT assume messy code == human-generated.
    - Does NOT assume long comments == AI-generated.
    - Does NOT assume repeated code == AI-generated.
    - Prefers returning `Uncertain / Inconclusive` when evidence is sparse or mixed.
    - Keeps confidence capped at `Low–Moderate` in heuristic-only mode.
    """

    def __init__(
        self,
        min_code_lines: int = 15,
        decision_margin: float = 16.0,
        ml_model: Any = None,
        analysis_mode: str = "heuristic",
        ml_uncertainty_threshold: float = 0.62,
    ) -> None:
        self.min_code_lines = max(1, min_code_lines)
        self.decision_margin = decision_margin
        self.ml_model = ml_model
        self.analysis_mode = analysis_mode  # "heuristic" | "auto" | "ml"
        self.ml_uncertainty_threshold = ml_uncertainty_threshold

    def _effective_mode(self) -> str:
        """Resolve which analysis backend actually runs."""
        if self.analysis_mode == "ml":
            return "ml" if self.ml_model is not None else "ml_unavailable"
        if self.analysis_mode == "auto":
            return "ml" if self.ml_model is not None else "heuristic_fallback"
        return "heuristic_only"

    def _evaluate_file_ml(self, parsed: ParsedFile, features: FileFeatures) -> FileAttribution:
        """Evaluate a parsed, sufficiently sized file using the trained RandomForest pipeline."""
        pred = self.ml_model.predict_file(
            features,
            uncertainty_threshold=self.ml_uncertainty_threshold,
        )
        model_version = str(self.ml_model.metadata.get("model_version", "1.0.0"))

        ai_signals: list[AttributionSignal] = []
        human_signals: list[AttributionSignal] = []
        uncertain_signals: list[AttributionSignal] = []

        for item in pred.top_contributing_features:
            fname = item["feature"]
            val = item["value"]
            h_med = item["human_median"]
            a_med = item["ai_median"]
            imp = item["global_importance"]
            closer = item["closer_to"]
            obs = f"{val} (train med: H={h_med}, AI={a_med})"
            expl = (
                f"Global RF importance {imp:.3f}. Observed value {val} is "
                + (
                    "closer to the AI-labelled training median."
                    if closer == "ai_like"
                    else "closer to the Human-labelled training median."
                    if closer == "human_like"
                    else "between the Human and AI training medians."
                )
            )
            if closer == "ai_like":
                ai_signals.append(AttributionSignal("ai_like", fname, obs, round(imp * 100, 2), expl))
            elif closer == "human_like":
                human_signals.append(AttributionSignal("human_like", fname, obs, round(imp * 100, 2), expl))
            else:
                uncertain_signals.append(AttributionSignal("uncertain", fname, obs, 0.0, expl))

        if pred.is_uncertain:
            classification = LABEL_UNCERTAIN
            conf_level = "Low"
            conf_reason = pred.uncertainty_reason
            explanation = (
                f"RandomForest output is close to the decision boundary "
                f"(p(AI)={pred.ai_probability:.2f}, p(Human)={pred.human_probability:.2f}; "
                f"threshold={self.ml_uncertainty_threshold:.2f}). Marked as Uncertain."
            )
        elif pred.predicted_class == "ai":
            classification = LABEL_ML_AI
            if pred.model_confidence >= 0.85:
                conf_level = "Moderate–High (model prob)"
            elif pred.model_confidence >= 0.72:
                conf_level = "Moderate (model prob)"
            else:
                conf_level = "Low–Moderate (model prob)"
            conf_reason = (
                f"RandomForest p(AI)={pred.ai_probability:.2f} (not a guaranteed authorship percentage; "
                "domain shift applies between VKR snippets and full projects)."
            )
            top_feats = ", ".join(s.feature.replace("_", " ") for s in ai_signals[:3]) or "combined feature profile"
            explanation = (
                f"ML model leans AI-likely (p(AI)={pred.ai_probability:.2f}, p(Human)={pred.human_probability:.2f}). "
                f"Key contributing features leaning AI-like: {top_feats}."
            )
        else:
            classification = LABEL_ML_HUMAN
            if pred.model_confidence >= 0.85:
                conf_level = "Moderate–High (model prob)"
            elif pred.model_confidence >= 0.72:
                conf_level = "Moderate (model prob)"
            else:
                conf_level = "Low–Moderate (model prob)"
            conf_reason = (
                f"RandomForest p(Human)={pred.human_probability:.2f} (not a guaranteed authorship percentage; "
                "domain shift applies between VKR snippets and full projects)."
            )
            top_feats = ", ".join(s.feature.replace("_", " ") for s in human_signals[:3]) or "combined feature profile"
            explanation = (
                f"ML model leans Human-likely (p(Human)={pred.human_probability:.2f}, p(AI)={pred.ai_probability:.2f}). "
                f"Key contributing features leaning Human-like: {top_feats}."
            )

        return FileAttribution(
            relative_path=parsed.relative_path,
            file_name=parsed.file_name,
            classification=classification,
            confidence_level=conf_level,
            confidence_reason=conf_reason,
            ai_signal_score=pred.ai_probability * 100.0,
            human_signal_score=pred.human_probability * 100.0,
            net_balance=(pred.ai_probability - pred.human_probability) * 100.0,
            signals_human=human_signals,
            signals_ai=ai_signals,
            signals_uncertain=uncertain_signals,
            explanation=explanation,
            analysis_status="analyzed",
            methodology_mode="ml_random_forest",
            ai_probability=pred.ai_probability,
            human_probability=pred.human_probability,
            model_confidence=pred.model_confidence,
            model_version=model_version,
            ml_prediction=pred.to_dict(),
        )

    def evaluate_file(self, parsed: ParsedFile, features: FileFeatures) -> FileAttribution:
        """Evaluate a single file using the configured ML model or heuristic engine."""
        eff_mode = self._effective_mode()

        if eff_mode == "ml_unavailable":
            return FileAttribution(
                relative_path=parsed.relative_path,
                file_name=parsed.file_name,
                classification=LABEL_UNCERTAIN,
                confidence_level="None",
                confidence_reason="ML mode was selected, but no trained model file is available.",
                ai_signal_score=0.0,
                human_signal_score=0.0,
                net_balance=0.0,
                signals_uncertain=[
                    AttributionSignal(
                        category="uncertain",
                        feature="ml_model_not_trained",
                        observed_value="unavailable",
                        weight=0.0,
                        explanation="Run `python train_model.py` or switch to Heuristic fallback mode.",
                    )
                ],
                explanation="ML model not trained. No ML prediction was made.",
                analysis_status="ml_unavailable",
                methodology_mode="ml_unavailable",
            )

        if parsed.read_error:
            return FileAttribution(
                relative_path=parsed.relative_path,
                file_name=parsed.file_name,
                classification=LABEL_UNCERTAIN,
                confidence_level="None",
                confidence_reason="File could not be read.",
                ai_signal_score=0.0,
                human_signal_score=0.0,
                net_balance=0.0,
                signals_uncertain=[
                    AttributionSignal(
                        category="uncertain",
                        feature="read_error",
                        observed_value="unreadable",
                        weight=0.0,
                        explanation=parsed.read_error,
                    )
                ],
                explanation=f"Unable to analyse file due to read error: {parsed.read_error}",
                analysis_status="read_error",
                error_message=parsed.read_error,
            )

        if not parsed.ast_parsed:
            err_msg = parsed.syntax_error.message if parsed.syntax_error else "Syntax error"
            return FileAttribution(
                relative_path=parsed.relative_path,
                file_name=parsed.file_name,
                classification=LABEL_UNCERTAIN,
                confidence_level="None",
                confidence_reason="AST parsing failed due to syntax error; structural features are incomplete.",
                ai_signal_score=0.0,
                human_signal_score=0.0,
                net_balance=0.0,
                signals_uncertain=[
                    AttributionSignal(
                        category="uncertain",
                        feature="syntax_error",
                        observed_value=f"line {parsed.syntax_error.lineno}" if parsed.syntax_error and parsed.syntax_error.lineno else "unknown line",
                        weight=0.0,
                        explanation=(
                            f"Syntax error prevented full AST analysis ({err_msg}). "
                            "Syntax errors can occur in incomplete human edits, snippets, or truncated AI outputs."
                        ),
                    )
                ],
                explanation=f"Classified as Uncertain because the file could not be parsed cleanly ({err_msg}).",
                analysis_status="syntax_error",
                error_message=err_msg,
            )

        if parsed.code_lines < self.min_code_lines:
            return FileAttribution(
                relative_path=parsed.relative_path,
                file_name=parsed.file_name,
                classification=LABEL_UNCERTAIN,
                confidence_level="Very Low",
                confidence_reason=f"Too few code lines ({parsed.code_lines} < {self.min_code_lines}) for meaningful signal analysis.",
                ai_signal_score=0.0,
                human_signal_score=0.0,
                net_balance=0.0,
                signals_uncertain=[
                    AttributionSignal(
                        category="uncertain",
                        feature="insufficient_sample_size",
                        observed_value=f"{parsed.code_lines} code lines",
                        weight=0.0,
                        explanation=(
                            "Short files (such as __init__.py, configs, or small scripts) do not carry enough "
                            "structural or stylistic information for heuristic attribution."
                        ),
                    )
                ],
                explanation=(
                    f"Only {parsed.code_lines} non-blank, non-comment code lines found "
                    f"(minimum threshold: {self.min_code_lines}). Marking as Uncertain."
                ),
                analysis_status="too_small",
            )

        if eff_mode == "ml":
            return self._evaluate_file_ml(parsed, features)

        st = features.structural
        doc = features.documentation
        nf = features.naming_formatting
        cx = features.complexity
        stat = features.statistical

        ai_signals: list[AttributionSignal] = []
        human_signals: list[AttributionSignal] = []
        uncertain_signals: list[AttributionSignal] = []

        # ------------------------------------------------------------------
        # 1. Documentation uniformity & template style (subtle, balanced)
        # ------------------------------------------------------------------
        doc_targets = st["num_functions"] + st["num_classes"]
        if doc_targets >= 3:
            if doc["docstring_frequency"] >= 0.85 and doc["structured_docstring_ratio"] >= 0.65:
                ai_signals.append(
                    AttributionSignal(
                        category="ai_like",
                        feature="structured_docstring_uniformity",
                        observed_value=(
                            f"{doc['docstring_frequency']*100:.0f}% documented, "
                            f"{doc['structured_docstring_ratio']*100:.0f}% structured tags"
                        ),
                        weight=14.0,
                        explanation=(
                            "Nearly every definition carries a uniformly templated docstring (e.g. Args:/Returns:). "
                            "Common in LLM outputs, though also standard in well-maintained team libraries."
                        ),
                    )
                )
            elif doc["docstring_frequency"] >= 0.75 and doc["structured_docstring_ratio"] < 0.25:
                uncertain_signals.append(
                    AttributionSignal(
                        category="uncertain",
                        feature="high_docstring_coverage_freeform",
                        observed_value=f"{doc['docstring_frequency']*100:.0f}% documented (free-form)",
                        weight=0.0,
                        explanation=(
                            "High docstring coverage without rigid template sections is common in both "
                            "concise human documentation and prompt-guided AI code."
                        ),
                    )
                )
            elif 0.15 <= doc["docstring_frequency"] <= 0.65:
                human_signals.append(
                    AttributionSignal(
                        category="human_like",
                        feature="selective_documentation",
                        observed_value=f"{doc['docstring_frequency']*100:.0f}% of definitions documented",
                        weight=11.0,
                        explanation=(
                            "Selective documentation (documenting some functions while omitting obvious ones) "
                            "often reflects iterative human authoring."
                        ),
                    )
                )
            elif doc["docstring_frequency"] == 0.0 and st["code_lines"] >= 40:
                human_signals.append(
                    AttributionSignal(
                        category="human_like",
                        feature="no_docstrings",
                        observed_value="0% documented",
                        weight=7.0,
                        explanation=(
                            "Absence of docstrings in a mid-sized file occurs more often in rapid human "
                            "prototyping, though minimal-prompt AI snippets also omit docstrings."
                        ),
                    )
                )

        # ------------------------------------------------------------------
        # 2. Informal markers (TODO/FIXME/HACK/WIP) vs explanatory prose
        # ------------------------------------------------------------------
        if doc["todo_fixme_count"] >= 1:
            weight = 14.0 if doc["todo_fixme_count"] >= 2 else 9.0
            human_signals.append(
                AttributionSignal(
                    category="human_like",
                    feature="informal_dev_notes",
                    observed_value=f"{doc['todo_fixme_count']} TODO/FIXME/HACK/WIP/TEMP marker(s)",
                    weight=weight,
                    explanation=(
                        "Inline work-in-progress notes (TODO/FIXME/HACK) typically reflect ongoing human "
                        "maintenance and trade-offs."
                    ),
                )
            )

        if doc["total_comment_count"] >= 4:
            if doc["explanatory_comment_ratio"] >= 0.75 and doc["comment_to_code_ratio"] >= 0.18:
                ai_signals.append(
                    AttributionSignal(
                        category="ai_like",
                        feature="dense_explanatory_comments",
                        observed_value=(
                            f"{doc['comment_to_code_ratio']*100:.1f}% comment/code ratio, "
                            f"{doc['explanatory_comment_ratio']*100:.0f}% multi-word prose"
                        ),
                        weight=10.0,
                        explanation=(
                            "Frequent multi-word narrative comments explaining adjacent code blocks can "
                            "indicate AI-generated explanations, though tutorials and careful human code also do this."
                        ),
                    )
                )
            elif 0.02 <= doc["comment_to_code_ratio"] <= 0.12 and doc["avg_comment_length_words"] <= 6.5:
                uncertain_signals.append(
                    AttributionSignal(
                        category="uncertain",
                        feature="moderate_terse_comments",
                        observed_value=f"{doc['comment_to_code_ratio']*100:.1f}% ratio, avg {doc['avg_comment_length_words']:.1f} words",
                        weight=0.0,
                        explanation="Moderate terse comments are strongly shared by both human and AI code.",
                    )
                )

        # ------------------------------------------------------------------
        # 3. Type annotation completeness (subtle signal only)
        # ------------------------------------------------------------------
        if st["num_functions"] >= 3:
            if st["type_annotation_ratio"] >= 0.90:
                ai_signals.append(
                    AttributionSignal(
                        category="ai_like",
                        feature="uniform_type_annotations",
                        observed_value=f"{st['type_annotation_ratio']*100:.0f}% of functions annotated",
                        weight=9.0,
                        explanation=(
                            "Near-complete type hinting across all functions is common in modern LLM output "
                            "AND in strictly typed Python codebases (mypy/pyright)."
                        ),
                    )
                )
            elif 0.20 <= st["type_annotation_ratio"] <= 0.75:
                human_signals.append(
                    AttributionSignal(
                        category="human_like",
                        feature="partial_type_annotations",
                        observed_value=f"{st['type_annotation_ratio']*100:.0f}% of functions annotated",
                        weight=8.0,
                        explanation=(
                            "Mixed/gradual type annotation coverage frequently arises when humans evolve "
                            "a codebase over time."
                        ),
                    )
                )

        # ------------------------------------------------------------------
        # 4. Formatting & naming uniformity (carefully balanced!)
        # ------------------------------------------------------------------
        # Note: Do NOT assume "clean formatting == AI". Only combine multiple
        # perfection signals mildly, and never assign huge weight.
        if (
            nf["formatting_consistency"] >= 0.96
            and nf["trailing_whitespace_ratio"] == 0.0
            and nf["lines_over_100_ratio"] == 0.0
            and nf["quote_style_consistency"] >= 0.90
            and st["code_lines"] >= 35
        ):
            ai_signals.append(
                AttributionSignal(
                    category="ai_like",
                    feature="high_formatting_uniformity",
                    observed_value=(
                        f"fmt {nf['formatting_consistency']:.2f}, "
                        f"quotes {nf['quote_style_consistency']*100:.0f}% uniform"
                    ),
                    weight=8.0,
                    explanation=(
                        "Very uniform formatting, zero trailing whitespace, and consistent quote style "
                        "can appear in AI output — OR in any human repo formatted with Black/Ruff."
                    ),
                )
            )
        elif (
            nf["trailing_whitespace_ratio"] >= 0.04
            or nf["quote_style_consistency"] < 0.72
            or nf["indent_consistency"] < 0.92
        ):
            human_signals.append(
                AttributionSignal(
                    category="human_like",
                    feature="organic_formatting_variation",
                    observed_value=(
                        f"trailing ws {nf['trailing_whitespace_ratio']*100:.1f}%, "
                        f"quote uniformity {nf['quote_style_consistency']*100:.0f}%"
                    ),
                    weight=12.0,
                    explanation=(
                        "Mixed quote styles, trailing whitespace, or slight indentation variance often "
                        "occur during manual editing without strict auto-formatters."
                    ),
                )
            )

        # Naming consistency & variable length
        if nf["avg_variable_name_length"] >= 9.5 and nf["short_var_ratio"] <= 0.05 and st["code_lines"] >= 30:
            ai_signals.append(
                AttributionSignal(
                    category="ai_like",
                    feature="consistently_verbose_identifiers",
                    observed_value=f"avg var len {nf['avg_variable_name_length']:.1f} chars",
                    weight=8.0,
                    explanation=(
                        "Consistently descriptive, multi-word variable names with almost no shorthand "
                        "are a weak signal observed in LLM code and readability-focused human code."
                    ),
                )
            )
        elif nf["short_var_ratio"] >= 0.16 and st["code_lines"] >= 25:
            human_signals.append(
                AttributionSignal(
                    category="human_like",
                    feature="terse_shorthand_variables",
                    observed_value=f"{nf['short_var_ratio']*100:.0f}% non-idiomatic short names",
                    weight=10.0,
                    explanation=(
                        "Frequent terse, domain-specific abbreviations are more typical of hands-on "
                        "human coding than default LLM outputs."
                    ),
                )
            )

        if st["num_functions"] >= 3 and nf["function_naming_consistency"] < 0.85:
            human_signals.append(
                AttributionSignal(
                    category="human_like",
                    feature="mixed_function_naming",
                    observed_value=f"{nf['function_naming_consistency']*100:.0f}% {nf['dominant_function_style']}",
                    weight=8.0,
                    explanation=(
                        "Mixing naming conventions (e.g. snake_case and camelCase) typically indicates "
                        "legacy edits, multiple authors, or manual prototyping."
                    ),
                )
            )

        # ------------------------------------------------------------------
        # 5. Structural variance & function length distribution
        # ------------------------------------------------------------------
        if st["num_functions"] >= 4:
            cv = stat["function_length_cv"]
            if cv <= 0.35 and 8 <= st["avg_function_length"] <= 35:
                ai_signals.append(
                    AttributionSignal(
                        category="ai_like",
                        feature="uniform_function_sizing",
                        observed_value=f"length CV {cv:.2f}, avg {st['avg_function_length']:.1f} lines",
                        weight=9.0,
                        explanation=(
                            "Very similar sizes across multiple functions can appear in generated boilerplate "
                            "or cleanly decomposed human modules."
                        ),
                    )
                )
            elif cv >= 0.85:
                human_signals.append(
                    AttributionSignal(
                        category="human_like",
                        feature="high_function_length_variance",
                        observed_value=f"length CV {cv:.2f} ({st['min_function_length']}–{st['max_function_length']} lines)",
                        weight=11.0,
                        explanation=(
                            "Wide variation in function sizes often reflects organic problem complexity "
                            "addressed incrementally by human developers."
                        ),
                    )
                )

        # ------------------------------------------------------------------
        # 6. Defensive try/except patterns & complexity
        # ------------------------------------------------------------------
        if st["num_functions"] >= 2:
            try_per_fn = st["num_try_except"] / st["num_functions"]
            if try_per_fn >= 0.65 and doc["docstring_frequency"] >= 0.70:
                ai_signals.append(
                    AttributionSignal(
                        category="ai_like",
                        feature="uniform_defensive_wrapping",
                        observed_value=f"{st['num_try_except']} try/except across {st['num_functions']} functions",
                        weight=8.0,
                        explanation=(
                            "Wrapping many documented functions in defensive try/except blocks is a common "
                            "AI generation pattern, though also used in resilient I/O code."
                        ),
                    )
                )

        if cx["max_cyclomatic_complexity"] >= 12 or st["max_nesting_depth"] >= 5:
            human_signals.append(
                AttributionSignal(
                    category="human_like",
                    feature="high_branching_complexity",
                    observed_value=(
                        f"max CC {cx['max_cyclomatic_complexity']:.0f}, "
                        f"max nesting {st['max_nesting_depth']}"
                    ),
                    weight=9.0,
                    explanation=(
                        "Deeply nested or high-complexity routines tend to appear more often in evolved "
                        "real-world human logic (though note: complexity alone does not prove authorship)."
                    ),
                )
            )
        elif 2.0 <= cx["avg_cyclomatic_complexity"] <= 4.5 and st["num_functions"] >= 3:
            uncertain_signals.append(
                AttributionSignal(
                    category="uncertain",
                    feature="typical_complexity_band",
                    observed_value=f"avg CC {cx['avg_cyclomatic_complexity']:.1f}",
                    weight=0.0,
                    explanation=(
                        "Moderate cyclomatic complexity (2–4.5) is equally typical of clean human code "
                        "and AI-generated functions."
                    ),
                )
            )

        # ------------------------------------------------------------------
        # 7. Repetition & structural similarity (explicitly NOT proof of AI!)
        # ------------------------------------------------------------------
        if cx["code_repetition_ratio"] >= 0.15 or cx["structural_similarity_max"] >= 0.80:
            uncertain_signals.append(
                AttributionSignal(
                    category="uncertain",
                    feature="code_repetition_or_similarity",
                    observed_value=(
                        f"line rep {cx['code_repetition_ratio']*100:.1f}%, "
                        f"max AST sim {cx['structural_similarity_max']:.2f}"
                    ),
                    weight=0.0,
                    explanation=(
                        "Repeated lines or structurally similar functions occur in CRUD handlers, tests, "
                        "human copy-paste, AND AI-generated templates. Treated as neutral/ambiguous."
                    ),
                )
            )

        # ------------------------------------------------------------------
        # 8. Statistical token diversity note
        # ------------------------------------------------------------------
        if stat["token_diversity"] > 0:
            if stat["token_diversity"] < 0.25 and stat["total_tokens"] >= 150:
                uncertain_signals.append(
                    AttributionSignal(
                        category="uncertain",
                        feature="low_token_diversity",
                        observed_value=f"TTR {stat['token_diversity']:.2f} ({stat['unique_tokens']}/{stat['total_tokens']})",
                        weight=0.0,
                        explanation=(
                            "Lower token diversity often correlates with file length or repetitive domain logic, "
                            "not necessarily authorship."
                        ),
                    )
                )

        # ------------------------------------------------------------------
        # 9. Compute transparent composite signal scores
        # ------------------------------------------------------------------
        # Max realistic weighted sum is ~66 (AI) / ~83 (human).
        # Scale gently and cap <= 85 so heuristic scores never falsely imply certainty.
        raw_ai = sum(s.weight for s in ai_signals)
        raw_human = sum(s.weight for s in human_signals)

        ai_score = clamp((raw_ai / 66.0) * 100.0, 0.0, 85.0)
        human_score = clamp((raw_human / 83.0) * 100.0, 0.0, 85.0)
        net_balance = ai_score - human_score  # positive => AI signals stronger, negative => Human signals stronger

        total_signal_strength = ai_score + human_score

        if total_signal_strength < 12.0:
            classification = LABEL_UNCERTAIN
            confidence_level = "Very Low"
            confidence_reason = "Very few distinguishing heuristic signals detected."
            explanation = (
                "Both AI-like and human-like heuristic signals are weak in this file. "
                "No directional estimate is defensible."
            )
        elif abs(net_balance) < self.decision_margin:
            classification = LABEL_UNCERTAIN
            confidence_level = "Low"
            confidence_reason = (
                f"AI-like ({ai_score:.1f}) and human-like ({human_score:.1f}) signal scores are "
                f"within the ambiguity margin (±{self.decision_margin:.0f})."
            )
            explanation = (
                "The file exhibits a balanced mix of AI-like and human-like style indicators, "
                "which is very common in modern edited or AI-assisted codebases."
            )
        elif net_balance >= self.decision_margin:
            classification = LABEL_AI
            if abs(net_balance) >= 34.0 and len(ai_signals) >= 3:
                confidence_level = "Low–Moderate"
                confidence_reason = (
                    "Multiple heuristic signals align in the AI-like direction, though heuristic-only "
                    "analysis can never confirm authorship (false positives occur on strictly formatted human code)."
                )
            else:
                confidence_level = "Low"
                confidence_reason = (
                    "Heuristic signals lean slightly AI-like with limited evidence; "
                    "treat strictly as an indicator to review manually."
                )
            top_feats = ", ".join(s.feature.replace("_", " ") for s in sorted(ai_signals, key=lambda x: -x.weight)[:3])
            explanation = (
                f"Heuristic estimate leans AI-like (signal balance +{net_balance:.1f}) primarily due to: "
                f"{top_feats}. Remember: disciplined human code formatted with modern linters can trigger identical signals."
            )
        else:
            classification = LABEL_HUMAN
            if abs(net_balance) >= 34.0 and len(human_signals) >= 3:
                confidence_level = "Low–Moderate"
                confidence_reason = (
                    "Multiple organic/editing heuristic signals align in the human-like direction, "
                    "though heuristic-only analysis cannot rule out heavily edited AI outputs."
                )
            else:
                confidence_level = "Low"
                confidence_reason = (
                    "Heuristic signals lean slightly human-like with limited evidence; "
                    "treat strictly as an indicator."
                )
            top_feats = ", ".join(s.feature.replace("_", " ") for s in sorted(human_signals, key=lambda x: -x.weight)[:3])
            explanation = (
                f"Heuristic estimate leans human-like (signal balance {net_balance:.1f}) primarily due to: "
                f"{top_feats}. Remember: minimal-prompt or edited AI code can share these traits."
            )

        if not uncertain_signals and not ai_signals and not human_signals:
            uncertain_signals.append(
                AttributionSignal(
                    category="uncertain",
                    feature="neutral_profile",
                    observed_value="no strong triggers",
                    weight=0.0,
                    explanation="No heuristic thresholds were strongly triggered for this file.",
                )
            )

        return FileAttribution(
            relative_path=parsed.relative_path,
            file_name=parsed.file_name,
            classification=classification,
            confidence_level=confidence_level,
            confidence_reason=confidence_reason,
            ai_signal_score=ai_score,
            human_signal_score=human_score,
            net_balance=net_balance,
            signals_human=human_signals,
            signals_ai=ai_signals,
            signals_uncertain=uncertain_signals,
            explanation=explanation,
            analysis_status="analyzed",
            methodology_mode=eff_mode,
        )

    def summarize_project(
        self,
        parsed_files: list[ParsedFile],
        attributions: list[FileAttribution],
    ) -> ProjectAttribution:
        """Aggregate file-level results into an honest project-level report.

        Uses code-line counts as weights for aggregate statistical scores when
        available, while explicitly refusing to claim exact authorship %.
        """
        eff_mode = self._effective_mode()
        is_ml_mode = eff_mode == "ml"
        total_files = len(parsed_files)
        analyzed_pairs = [
            (p, a)
            for p, a in zip(parsed_files, attributions)
            if a.analysis_status == "analyzed"
        ]
        analyzed = [a for _, a in analyzed_pairs]
        too_small = sum(1 for a in attributions if a.analysis_status == "too_small")
        syntax_err = sum(1 for a in attributions if a.analysis_status == "syntax_error")
        read_err = sum(1 for a in attributions if a.analysis_status == "read_error")

        human_likely = sum(1 for a in attributions if a.classification in {LABEL_HUMAN, LABEL_ML_HUMAN})
        ai_likely = sum(1 for a in attributions if a.classification in {LABEL_AI, LABEL_ML_AI})
        uncertain = sum(1 for a in attributions if a.classification == LABEL_UNCERTAIN)

        total_lines = sum(p.total_lines for p in parsed_files)
        total_code = sum(p.code_lines for p in parsed_files)
        total_blank = sum(p.blank_lines for p in parsed_files)
        total_comment = sum(p.comment_only_lines + p.inline_comment_lines for p in parsed_files)
        total_doc = sum(p.docstring_lines for p in parsed_files)
        total_funcs = sum(len(p.functions) for p in parsed_files)
        total_classes = sum(len(p.classes) for p in parsed_files)

        analyzed_code_lines = sum(p.code_lines for p, _ in analyzed_pairs)
        weighted_ai: Optional[float] = None
        weighted_human: Optional[float] = None

        if analyzed:
            mean_ai = sum(a.ai_signal_score for a in analyzed) / len(analyzed)
            mean_human = sum(a.human_signal_score for a in analyzed) / len(analyzed)
            mean_balance = sum(a.net_balance for a in analyzed) / len(analyzed)
            if analyzed_code_lines > 0:
                weighted_ai = sum(a.ai_signal_score * p.code_lines for p, a in analyzed_pairs) / analyzed_code_lines
                weighted_human = sum(a.human_signal_score * p.code_lines for p, a in analyzed_pairs) / analyzed_code_lines
        else:
            mean_ai = mean_human = mean_balance = 0.0

        model_status_info: dict[str, Any] = {"is_trained": False, "status_label": "ML model not trained"}
        model_version: Optional[str] = None
        if self.ml_model is not None:
            model_version = str(self.ml_model.metadata.get("model_version", "1.0.0"))
            model_status_info = {
                "is_trained": True,
                "status_label": "ML model trained & loaded",
                "model_version": model_version,
                "dataset_source": self.ml_model.metadata.get("dataset_source", ""),
                "total_training_feature_rows": self.ml_model.metadata.get("total_training_feature_rows", 0),
                "human_samples": self.ml_model.metadata.get("human_samples", 0),
                "ai_samples": self.ml_model.metadata.get("ai_samples", 0),
                "metrics": self.ml_model.metadata.get("metrics", {}),
                "cross_validation": self.ml_model.metadata.get("cross_validation", {}),
            }

        disclaimer = ML_METHODOLOGY_DISCLAIMER if is_ml_mode else METHODOLOGY_DISCLAIMER
        proj_mode = "ml_random_forest" if is_ml_mode else eff_mode

        if eff_mode == "ml_unavailable":
            overall = LABEL_UNCERTAIN
            overall_conf = "None"
            summary = (
                "ML mode was requested, but no trained RandomForest model is available. "
                "No ML predictions were generated."
            )
        elif not analyzed:
            overall = LABEL_UNCERTAIN
            overall_conf = "None"
            summary = (
                "No files contained enough parseable code to perform evaluation. "
                "The project assessment is Unknown / Uncertain."
            )
        elif is_ml_mode:
            w_ai = weighted_ai if weighted_ai is not None else mean_ai
            w_human = weighted_human if weighted_human is not None else mean_human
            w_diff = w_ai - w_human
            threshold_diff = (self.ml_uncertainty_threshold - 0.5) * 200.0
            if w_diff >= threshold_diff:
                overall = LABEL_ML_AI
                overall_conf = "Low–Moderate (domain shift caveat)"
                summary = (
                    f"Using code-line-weighted RandomForest outputs across {len(analyzed)} analysed file(s) "
                    f"({analyzed_code_lines} code lines), the aggregate estimate leans AI-likely "
                    f"(weighted mean p(AI)={w_ai:.1f} vs p(Human)={w_human:.1f}; "
                    f"file counts: {ai_likely} AI-likely, {human_likely} Human-likely, {uncertain} Uncertain). "
                    "This is NOT a verified percentage of AI-written code."
                )
            elif w_diff <= -threshold_diff:
                overall = LABEL_ML_HUMAN
                overall_conf = "Low–Moderate (domain shift caveat)"
                summary = (
                    f"Using code-line-weighted RandomForest outputs across {len(analyzed)} analysed file(s) "
                    f"({analyzed_code_lines} code lines), the aggregate estimate leans Human-likely "
                    f"(weighted mean p(Human)={w_human:.1f} vs p(AI)={w_ai:.1f}; "
                    f"file counts: {human_likely} Human-likely, {ai_likely} AI-likely, {uncertain} Uncertain). "
                    "This is NOT a verified percentage of human-written code."
                )
            else:
                overall = LABEL_UNCERTAIN
                overall_conf = "Low"
                summary = (
                    f"Across {len(analyzed)} analysed file(s) ({analyzed_code_lines} code lines), "
                    f"code-line-weighted RandomForest estimates are mixed or within the uncertainty band "
                    f"(weighted mean p(AI)={w_ai:.1f} vs p(Human)={w_human:.1f}; "
                    f"file counts: {human_likely} Human-likely, {ai_likely} AI-likely, {uncertain} Uncertain)."
                )
        elif mean_balance >= self.decision_margin:
            overall = LABEL_AI
            overall_conf = "Low"
            summary = (
                f"Across {len(analyzed)} sufficiently sized Python files, average heuristic signal scores "
                f"lean toward AI-like patterns (AI signals {mean_ai:.1f} vs Human signals {mean_human:.1f}; "
                f"file counts: {ai_likely} AI-likely, {human_likely} Human-likely, {uncertain} Uncertain). "
                "This is strictly a heuristic estimate, NOT measured authorship."
            )
        elif mean_balance <= -self.decision_margin:
            overall = LABEL_HUMAN
            overall_conf = "Low"
            summary = (
                f"Across {len(analyzed)} sufficiently sized Python files, average heuristic signal scores "
                f"lean toward human-like patterns (Human signals {mean_human:.1f} vs AI signals {mean_ai:.1f}; "
                f"file counts: {human_likely} Human-likely, {ai_likely} AI-likely, {uncertain} Uncertain). "
                "This is strictly a heuristic estimate, NOT measured authorship."
            )
        else:
            overall = LABEL_UNCERTAIN
            overall_conf = "Low"
            summary = (
                f"Across {len(analyzed)} sufficiently sized Python files, observable signals are mixed or "
                f"close to neutral (AI signals {mean_ai:.1f} vs Human signals {mean_human:.1f}; "
                f"file counts: {human_likely} Human-likely, {ai_likely} AI-likely, {uncertain} Uncertain). "
                "No single authorship profile dominates."
            )

        return ProjectAttribution(
            total_files=total_files,
            analyzed_files=len(analyzed),
            too_small_files=too_small,
            syntax_error_files=syntax_err,
            read_error_files=read_err,
            human_likely_files=human_likely,
            ai_likely_files=ai_likely,
            uncertain_files=uncertain,
            total_lines=total_lines,
            total_code_lines=total_code,
            total_blank_lines=total_blank,
            total_comment_lines=total_comment,
            total_docstring_lines=total_doc,
            total_functions=total_funcs,
            total_classes=total_classes,
            mean_ai_signal_score=mean_ai,
            mean_human_signal_score=mean_human,
            mean_net_balance=mean_balance,
            overall_assessment=overall,
            overall_confidence=overall_conf,
            summary_text=summary,
            methodology_mode=proj_mode,
            disclaimer=disclaimer,
            weighted_ai_score=weighted_ai,
            weighted_human_score=weighted_human,
            analyzed_code_lines=analyzed_code_lines,
            model_version=model_version,
            model_status=model_status_info,
        )


def evaluate_with_labelled_dataset(
    feature_rows: list[dict[str, Any]],
    feature_columns: list[str],
    label_column: str,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Optional P2 hook for future ML integration using a REAL labelled dataset.

    This function is NOT called by default because no verified labelled dataset is
    bundled with this app. Never pass fabricated data.
    """
    if len(feature_rows) < 20:
        raise ValueError("At least 20 real labelled samples are required for a held-out ML evaluation.")

    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split

    df = pd.DataFrame(feature_rows)
    X = df[feature_columns].fillna(0.0)
    y = df[label_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    return {
        "model": clf,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "classification_report": classification_report(y_test, preds, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "classes": [str(c) for c in clf.classes_],
    }
