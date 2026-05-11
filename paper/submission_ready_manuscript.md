# Machine-Learning-Enhanced External Audit Fraud-Risk Assessment

## Abstract

This paper develops a submission-ready machine-learning framework for external audit fraud-risk assessment and demonstrates the framework with a transparent, reproducible synthetic firm-year dataset. The study is motivated by a practical audit problem: material fraud is uncommon, heterogeneous, and often hidden behind combinations of weak signals rather than one obvious red flag. Traditional risk assessment and professional judgment remain essential, but supervised learning can strengthen audit planning by ranking observations, surfacing nonlinear interactions, and creating a disciplined record of why selected clients, accounts, or transactions require deeper attention (PCAOB, 2024a, 2024b; IAASB, 2025; ACFE, 2024).

The empirical demonstration uses 3,200 synthetic firm-year observations from 2016 to 2024. The variables mimic information that an audit team could assemble in a real implementation, including financial ratios, accrual-quality indicators, internal-control flags, governance and management-change indicators, audit-complexity measures, market-pressure variables, and industry labels. The realized synthetic fraud-label rate is 18.0%. Penalized logistic regression, random forest, gradient boosting, and a shallow neural network are compared using ROC-AUC, precision-recall AUC, balanced accuracy, F1 score, Brier score, calibration curves, confusion matrices, feature importance, and risk-decile lift analysis (Brier, 1950; Fawcett, 2006; Saito and Rehmsmeier, 2015; Guo et al., 2017).

The strongest demonstration model by ROC-AUC is Logistic regression (ROC-AUC = 0.880), but the paper emphasizes that model choice in audit should not be driven by discrimination alone. Calibration, interpretability, leakage prevention, documentation, and human review are equally important because audit analytics should support professional skepticism and audit evidence rather than replace them (Bell and Carcello, 2000; Vasarhelyi et al., 2015; Appelbaum et al., 2017; Lundberg and Lee, 2017). The paper also cites adaptive and interpretable machine-learning research, including DeepCut, as an example of how flexible prediction can be combined with interpretable decision boundaries and domain-informed structure (Moussa et al., 2026).

## Keywords

external audit; financial statement fraud; fraud-risk assessment; audit analytics; machine learning; calibration; explainable artificial intelligence; professional skepticism; model governance; synthetic demonstration data

## 1. Introduction

Financial statement fraud remains one of the most difficult risks faced by external auditors because it is rare, intentional, and often concealed through management override, collusion, incomplete records, or carefully constructed narratives. Professional standards therefore require auditors to identify and assess risks of material misstatement and to respond to fraud risks with appropriate procedures, but they do not reduce fraud assessment to a mechanical checklist (PCAOB, 2024a, 2024b; IAASB, 2025). The challenge for modern audit practice is to use increasingly rich data without weakening the central role of skepticism, evidence, and professional judgment (Nelson, 2009; Brown-Liburd et al., 2015).

Audit teams now have access to far more information than traditional analytical procedures were designed to process. Engagement files may contain financial ratios, journal-entry data, internal-control observations, governance changes, revenue-contract metadata, management estimates, legal contingencies, public-market signals, and prior-audit history. Machine learning can organize these signals into ranked risk scores, but the resulting scores must be linked to audit assertions and procedures rather than treated as stand-alone conclusions (Vasarhelyi et al., 2015; Appelbaum et al., 2017; Earley, 2015; Issa et al., 2016).

The central premise of this paper is that machine learning is most useful in external audit when it operates as a decision-support layer. It should help auditors decide where to focus attention, which unusual patterns deserve inquiry, and which evidence-gathering procedures should be expanded. It should not provide an audit opinion, replace fraud brainstorming, or eliminate the need to understand client-specific incentives and controls (Bell and Carcello, 2000; PCAOB, 2024b; IAASB, 2025).

This paper responds to two gaps in the literature. First, many conceptual audit-analytics papers argue that machine learning can improve detection, but they often provide limited reproducible code, limited model diagnostics, or limited discussion of how model scores map to audit procedures. Second, many fraud-prediction studies emphasize accuracy or ROC-AUC while giving less attention to precision-recall performance, calibration, threshold choice, interpretability, and governance safeguards that are essential for audit use (Perols, 2011; West and Bhattacharya, 2016; Appelbaum et al., 2017; Guo et al., 2017).

The paper therefore contributes a reproducible template for empirical demonstration and eventual real-data implementation. Because the user has not supplied approved confidential audit data for this version, the empirical component uses synthetic demonstration data. This choice is transparent: the synthetic data support methods, code, figures, and workflow design, but they do not provide evidence about the real-world prevalence or determinants of fraud (Kohavi, 1995; Hastie et al., 2009; Witten et al., 2016).

A broader methodological theme is that high-quality machine learning in high-stakes domains should be flexible but interpretable. In climate applications, DeepCut illustrates how adaptive neural thresholds can improve prediction while retaining explicit, domain-relevant cutoff structures. The audit setting is different, but the principle is transferable: flexible models should be designed so that their decision boundaries, thresholds, and risk explanations remain reviewable by domain experts (Moussa et al., 2026; Lundberg and Lee, 2017; Molnar, 2022).

## 2. Audit Standards and Professional Setting

Fraud-risk assessment begins with an understanding of the entity, its environment, its controls, and the risks that could cause material misstatement. PCAOB AS 2110 establishes requirements for identifying and assessing risks of material misstatement, while PCAOB AS 2401 focuses on the auditor's responsibilities when considering fraud in a financial statement audit. These standards support the use of analytical information, but they place responsibility for judgment and response on the auditor (PCAOB, 2024a, 2024b).

Fraud risk differs from ordinary estimation risk because concealment is often intentional. A model that ranks observations can support fraud brainstorming by showing where combinations of pressure, opportunity, and rationalization proxies appear unusual. However, such a model cannot infer intent directly, cannot observe undisclosed collusion, and cannot by itself provide sufficient appropriate audit evidence (Albrecht et al., 2018; Rezaee, 2005; PCAOB, 2024b).

The revised ISA 240 places renewed emphasis on a fraud lens in risk identification, risk assessment, and responses to identified risks. This emphasis is compatible with machine learning if analytics are used to sharpen inquiry and audit planning rather than to automate conclusions. In this paper, the fraud-risk model is therefore framed as a structured risk-screening tool, not as a substitute for audit evidence (IAASB, 2025; IAASB, 2025b).

The audit risk model also requires attention to materiality and response. A high-risk score might justify expanded substantive procedures, additional partner review, more detailed testing of journal entries, or reduced reliance on controls. A low-risk score does not justify ignoring fraud risks because professional standards require auditors to maintain skepticism and to respond to risks at the financial-statement and assertion levels (PCAOB, 2024a, 2024b, 2024c).

Internal-control frameworks are also relevant because weak controls can create opportunity for misstatement. COSO's Internal Control-Integrated Framework emphasizes control environment, risk assessment, control activities, information and communication, and monitoring. Machine-learning features related to internal-control weaknesses, management turnover, prior restatement, or related-party transactions should therefore be interpreted in relation to the broader control environment rather than as isolated predictors (COSO, 2013; Dechow et al., 2011; Bell and Carcello, 2000).

## 3. Literature Review

Classical fraud-prediction research often begins with financial ratios and accrual-related measures. Beneish's M-score uses accounting variables to identify earnings manipulation risk, while Dechow et al. develop an F-score to predict material accounting misstatements. These approaches show that structured accounting features can carry meaningful fraud-risk information, but they also demonstrate that fraud is difficult to detect with simple variables alone (Beneish, 1999; Dechow et al., 2011; Perols, 2011).

Audit-focused decision-aid research shows that structured models can support professional judgment when they are transparent, relevant, and integrated into the audit process. Bell and Carcello developed a decision aid for assessing fraudulent financial reporting risk, and subsequent work emphasized that decision aids must be designed around auditor cognition, task structure, and evidence use (Bell and Carcello, 2000; Eining et al., 1997; Rose and Rose, 2003).

Machine learning expanded the fraud-detection toolkit beyond linear decision rules. Logistic regression, decision trees, neural networks, support vector machines, random forests, and ensemble methods have all been used to classify fraudulent or misstated financial statements. However, the audit value of these models depends on validation design, class imbalance, threshold selection, and whether outputs can be translated into audit actions (Kirkos et al., 2007; Perols, 2011; Ngai et al., 2011; West and Bhattacharya, 2016).

Big data and audit analytics literature argues that auditors can benefit from larger, more diverse sources of information, including full-population testing, text, process logs, and external signals. These opportunities also create risks: data quality problems, privacy restrictions, false precision, overfitting, and poor documentation can weaken rather than strengthen assurance if governance is inadequate (Brown-Liburd et al., 2015; Vasarhelyi et al., 2015; Appelbaum et al., 2017; Moffitt et al., 2018).

Performance evaluation is a central issue in fraud-risk modeling because fraud labels are typically rare. ROC-AUC is useful for discrimination across thresholds, but precision-recall AUC is often more informative when the positive class is rare. Calibration is also essential because audit planning may use predicted probabilities or risk bands, not only ranks (Fawcett, 2006; Saito and Rehmsmeier, 2015; Brier, 1950; Niculescu-Mizil and Caruana, 2005).

Interpretability is particularly important in audit because a model score must be connected to assertions, controls, accounts, or procedures. Feature importance, partial dependence, local explanations, and SHAP values can help translate model output into a reviewable rationale, but explanations should not be confused with causal proof. They describe model behavior and must be interpreted through audit knowledge (Lundberg and Lee, 2017; Molnar, 2022; Ribeiro et al., 2016).

Recent AI-governance discussions in auditing emphasize accountability, documentation, validation, and human oversight. These issues matter because external audit is a high-stakes setting with regulatory review, litigation risk, and public-interest implications. A model that cannot be validated or explained may be inappropriate even if it produces strong apparent accuracy (Kokina and Davenport, 2017; Issa et al., 2016; Appelbaum et al., 2017; PCAOB, 2024b).

## 4. Research Design and Demonstration Data

The empirical component is intentionally designed as a reproducible demonstration rather than a claim about real-company fraud prevalence. The synthetic dataset contains 3,200 firm-year observations from 2016 through 2024 and includes financial ratios, accrual-related variables, internal-control indicators, governance indicators, audit-complexity measures, market-pressure proxies, and industry labels. This design allows the paper to demonstrate a complete machine-learning workflow without exposing confidential client data (Kohavi, 1995; Hastie et al., 2009; Witten et al., 2016).

The outcome is a synthetic fraud label generated from a nonlinear data-generating process. Fraud probability increases with internal-control weakness, prior restatement, related-party transactions, auditor change, management turnover, accrual-quality concerns, high leverage, weak operating cash flow, analyst dispersion, and audit complexity. These signals are inspired by prior fraud-risk literature, but the generated coefficients should not be interpreted as empirical estimates from real markets (Bell and Carcello, 2000; Beneish, 1999; Dechow et al., 2011; ACFE, 2024).

The dataset also includes industry variation and interaction effects. For example, high sales growth combined with negative operating cash flow is treated as riskier than high sales growth alone, and high market-to-book values combined with low profitability may indicate incentive pressure. These interactions reflect the audit idea that risk often emerges from combinations of conditions rather than from isolated red flags (Albrecht et al., 2018; Rezaee, 2005; Perols, 2011).

A real implementation would replace the synthetic file with approved client, engagement, market, or regulatory data. The same code could be used after replacing the data-loading step, documenting variable definitions, checking confidentiality restrictions, and validating labels. A publication-ready empirical paper should not make claims about actual fraud determinants unless the underlying real dataset is legally, ethically, and methodologically appropriate (ACFE, 2024; PCAOB, 2024a; IAASB, 2025).

## 4.1 Data Sources for a Real Implementation

A deployable version of the framework could use audited financial statements, accounting ratios, accrual measures, revenue growth, debt covenants, market signals, analyst dispersion, internal-control reports, auditor changes, restatement indicators, enforcement releases, and textual disclosures. The most important requirement is timing: predictors must be observable before the audit decision that the model is intended to support (Dechow et al., 2011; Beneish, 1999; PCAOB, 2024a).

Governance data can include board composition, management turnover, related-party disclosures, auditor tenure, audit fees, and prior deficiencies. Control-related data can include internal-control weakness indicators, process deviations, system-access logs, manual journal entries, and control-testing exceptions. These variables should be connected to audit assertions and control objectives rather than used as generic columns in a prediction table (COSO, 2013; Bell and Carcello, 2000; Brown-Liburd et al., 2015).

Textual data offer additional opportunities. Management discussion and analysis, footnotes, earnings calls, audit committee minutes, and legal disclosures can contain linguistic signals of uncertainty, pressure, or unusual narrative change. Natural language processing can be useful, but it must be governed carefully because textual models may encode style, industry, or disclosure convention rather than fraud risk (Kogan et al., 2009; Loughran and McDonald, 2011; Appelbaum et al., 2017).

## 4.2 Variable Dictionary and Construct Validity

Construct validity is central in audit analytics because a variable must correspond to a meaningful audit concept. Leverage can proxy financing pressure, low operating cash flow can proxy liquidity strain, accrual quality can proxy estimation risk, and internal-control weakness can proxy opportunity for misstatement. However, these meanings are context-dependent and should be reviewed by audit professionals before model deployment (Beneish, 1999; Dechow et al., 2011; COSO, 2013).

Some variables can have different interpretations across industries. High growth may be ordinary for a young technology company but unusual for a mature manufacturer. High leverage may be normal in capital-intensive industries but risky in firms with weak cash flow. Industry controls and human review therefore remain necessary even when the machine-learning model includes industry indicators (Perols, 2011; West and Bhattacharya, 2016; Hastie et al., 2009).

The synthetic dataset is documented in the GitHub package with a CSV file, variable dictionary, generated tables, and a full Python script that recreates the data and figures. This is important because reproducibility strengthens a methodological demonstration even when the data are synthetic (Kohavi, 1995; Witten et al., 2016; Appelbaum et al., 2017).

## 5. Machine-Learning Methodology

The methodology compares four supervised-learning models under a common train-test split and feature set. Logistic regression provides a transparent baseline and is useful when relationships are approximately monotone. Random forests can capture nonlinearities and interactions by averaging many decision trees. Gradient boosting can improve predictive performance by sequentially fitting residual patterns. A shallow neural network provides a flexible nonlinear benchmark but requires careful validation and calibration (Breiman, 2001; Friedman, 2001; Hastie et al., 2009; Goodfellow et al., 2016).

Feature preprocessing is model-specific. Logistic regression and the neural network use standardized continuous predictors because optimization and coefficient interpretation are affected by scale. Tree-based models do not require standardization. Categorical industry variables are one-hot encoded. These choices are documented to reduce leakage risk and to make the analysis reproducible (Hastie et al., 2009; Witten et al., 2016; Kohavi, 1995).

The sample is split into training and test sets using stratification to preserve fraud-label prevalence. In a real audit study, a chronological split or firm-level holdout would often be preferable because auditors use past information to assess future or current risks. A random split is acceptable here because the objective is demonstration, but the paper explicitly recommends stronger validation before deployment (Kohavi, 1995; King and Zeng, 2001; PCAOB, 2024a).

The evaluation metrics are chosen to reflect both prediction and audit relevance. ROC-AUC measures ranking ability across all thresholds. Precision-recall AUC is important when fraud labels are uncommon. Accuracy can be misleading because a model can perform well on the majority non-fraud class while missing many fraud cases. Balanced accuracy and F1 score provide threshold-sensitive views of minority-class performance (Fawcett, 2006; Saito and Rehmsmeier, 2015; King and Zeng, 2001).

Calibration is evaluated because auditors may interpret a score as a probability or map probability bands to procedures. Brier score measures the squared error of probabilistic forecasts, and calibration curves compare predicted probabilities with observed fraud frequency. A model with strong ranking but poor calibration may still be useful for prioritization, but it should not be presented as a reliable probability engine without recalibration (Brier, 1950; Niculescu-Mizil and Caruana, 2005; Guo et al., 2017).

Interpretability is evaluated through feature importance, confusion matrices, and risk-decile lift. These diagnostics support reviewable audit planning: feature importance identifies drivers of the score, confusion matrices show threshold-specific classification outcomes, and decile lift shows whether high-risk groups concentrate fraud labels. These tools should be paired with human review and audit procedure mapping (Lundberg and Lee, 2017; Molnar, 2022; Bell and Carcello, 2000).

## 5.1 Leakage Prevention and Validation Discipline

Leakage prevention is essential because audit analytics can accidentally include variables that would not be available at the time of the audit decision. Examples include future restatement outcomes, enforcement events after the audit, post-period corrections, or variables generated by the investigation process itself. Leakage can produce impressive validation results while failing in practice (Kohavi, 1995; Hastie et al., 2009; PCAOB, 2024a).

A real implementation should maintain a formal leakage checklist. Each feature should be reviewed for source, timing, availability, transformation, and relationship to the label. The validation sample should reflect the intended use case: firm-level holdouts for new-client generalization, chronological holdouts for future-period use, and industry holdouts for cross-sector deployment (Kohavi, 1995; Brown-Liburd et al., 2015; Appelbaum et al., 2017).

Threshold selection should be documented before use. A threshold used for engagement planning may differ from a threshold used for journal-entry testing or partner review. High thresholds can conserve audit resources but miss some risks, while low thresholds can increase coverage but generate many false positives. This tradeoff must be tied to materiality, cost, risk tolerance, and procedure design (PCAOB, 2024b, 2024c; Saito and Rehmsmeier, 2015).

## 6. Empirical Demonstration Results

The empirical demonstration is designed to show the complete workflow from data construction to audit interpretation. Because the dataset is synthetic, the results should be read as proof of reproducible method rather than as evidence about real fraud prevalence. The value of the section is that it demonstrates how model diagnostics, tables, and figures can be reported in a transparent and submission-ready way (Kohavi, 1995; Witten et al., 2016; Appelbaum et al., 2017).

The data-overview dashboard summarizes the synthetic sample and displays correlations among selected predictors. The heatmap is a diagnostic rather than a causal analysis: it helps identify redundancy, potential construct overlap, and relationships that may require explanation before model fitting. In audit analytics, such exploratory review is important because variables can appear predictive for procedural, timing, or data-quality reasons rather than for substantive fraud reasons (Beneish, 1999; Dechow et al., 2011; Brown-Liburd et al., 2015).

The model-performance dashboard compares discrimination, precision-recall performance, threshold metrics, and calibration. The demonstration shows that no single metric should control model selection. A model with the highest ROC-AUC may not have the best calibration or the best threshold-specific performance; therefore, audit teams should select models based on the intended audit use case (Fawcett, 2006; Saito and Rehmsmeier, 2015; Guo et al., 2017).

The interpretability dashboard links model output to audit reasoning. In this demonstration, internal-control weakness, related-party transactions, auditor change, prior restatement, and management turnover are strong risk drivers. These are plausible audit red flags, but they are synthetic. The correct lesson is methodological: a model should provide reason codes that can be reviewed by auditors and mapped to procedures (Bell and Carcello, 2000; COSO, 2013; Lundberg and Lee, 2017).

The risk-decile view is especially useful for planning because it translates a continuous model score into ordered risk groups. If the highest decile contains a substantially higher fraud-label rate than the base rate, the model can support targeted testing. However, the decile chart should not be used to ignore lower deciles; it is a prioritization device, not a substitute for professional skepticism or required audit procedures (PCAOB, 2024b; IAASB, 2025; ACFE, 2024).

## 6.1 Interpretation of Model Comparison

The logistic model remains valuable even when more complex models are available because it provides transparent coefficients and stable baseline performance. In regulated settings, a simpler model may be preferable if its performance is adequate and its explanations are more accessible to audit teams, reviewers, and inspectors (Hastie et al., 2009; Bell and Carcello, 2000; PCAOB, 2024a).

Tree-based ensembles can capture nonlinear relationships and interactions that are difficult to specify manually. In fraud-risk assessment, such interactions matter because risk may arise from combinations of incentive, opportunity, and unusual accounting patterns. Nevertheless, ensemble models require careful validation because they can overfit noisy patterns if the sample is small or labels are weak (Breiman, 2001; Friedman, 2001; Perols, 2011).

The neural network provides a flexible benchmark, but flexibility alone does not guarantee audit usefulness. Neural networks can be harder to explain, more sensitive to preprocessing, and more prone to overfitting when data are limited. If used in audit, they should be accompanied by calibration diagnostics, sensitivity analysis, and robust explanation methods (Goodfellow et al., 2016; Guo et al., 2017; Lundberg and Lee, 2017).

## 7. Audit Implementation Framework

A machine-learning fraud-risk model should be embedded into an audit workflow rather than used as a separate black box. The audit team should first define the decision supported by the model: engagement planning, account-level risk assessment, journal-entry selection, vendor testing, revenue-contract review, estimate review, or disclosure analysis. Each decision requires different data, labels, thresholds, and evidence responses (PCAOB, 2024a, 2024b; IAASB, 2025).

The model score should map to procedures. High-risk revenue accounts may trigger expanded cutoff testing, contract review, confirmation procedures, or cash-receipt testing. High-risk related-party profiles may trigger expanded completeness procedures and review of board minutes, legal confirmations, and ownership information. High-risk estimate profiles may trigger specialist involvement or independent expectation testing (PCAOB, 2024b, 2024c; Bell and Carcello, 2000).

Documentation is central to defensibility. The audit file should identify the model version, data sources, feature definitions, validation evidence, threshold rationale, explanation outputs, and procedures performed in response to model output. If the engagement team overrides a model flag, the reason should be documented. If the team expands procedures because of a model flag, the evidence obtained should be linked to the assessed risk (PCAOB, 2024a, 2024b; IAASB, 2025).

Human review also protects against false precision. A high model score may reflect a known risk that has already been addressed by strong controls or additional audit work. A low score may miss a qualitative risk that is not represented in the data. Professional skepticism therefore applies both to management representations and to model outputs (Nelson, 2009; Brown-Liburd et al., 2015; Kokina and Davenport, 2017).

## 7.1 Examples of Model-Informed Audit Responses

A score driven by weak operating cash flow, high sales growth, and large accruals may suggest a need for stronger revenue-recognition procedures. The audit team could expand cutoff testing, inspect contracts for unusual terms, test collectability assumptions, compare cash receipts after year end, or perform disaggregated revenue analytics. The model does not conclude that revenue is misstated; it points to a pattern that deserves evidence (Beneish, 1999; Dechow et al., 2011; PCAOB, 2024b).

A score driven by related-party transactions and audit complexity may lead to expanded procedures over related-party completeness and disclosure. The team could review board minutes, legal confirmations, management representations, vendor/customer master files, beneficial ownership information, and unusual manual journal entries. If the model explanation indicates that related-party features are central, the response should address that specific risk (Bell and Carcello, 2000; PCAOB, 2024b; COSO, 2013).

A score driven by internal-control weaknesses, prior restatement, and auditor change may suggest elevated control risk and the need for more experienced engagement-team involvement. The audit team could revise reliance on controls, perform additional walkthroughs, increase sample sizes, or involve specialists. These actions connect analytics to the core audit principle that assessed risk should influence the nature, timing, and extent of procedures (PCAOB, 2024a, 2024c; IAASB, 2025).

A score driven by market variables, such as valuation pressure and analyst dispersion, may suggest management-incentive risk. The audit response could focus on estimates, impairment assumptions, revenue forecasts, non-GAAP measures, and disclosure consistency. The model score is not evidence of fraud, but it can help structure inquiry and direct audit effort to relevant assertions (Albrecht et al., 2018; Rezaee, 2005; ACFE, 2024).

## 8. AI Governance and Safeguards

Responsible machine learning in external audit requires safeguards across the model life cycle. The first safeguard is data provenance. Audit teams should know where each variable came from, when it was available, how it was transformed, and whether it is reliable for audit purposes. Data provenance protects against both technical errors and documentation weaknesses (COSO, 2013; PCAOB, 2024a; Appelbaum et al., 2017).

The second safeguard is leakage prevention. Leakage occurs when predictors include information that would not have been available at the time of the audit decision or that is mechanically related to the outcome. Every audit analytics project should include a leakage screen before model fitting and again before deployment (Kohavi, 1995; Hastie et al., 2009; Brown-Liburd et al., 2015).

The third safeguard is independent validation. Validation should include out-of-sample testing, leakage checks, sensitivity analysis, calibration review, and review of false positives and false negatives. In audit settings, false negatives may be especially costly because they represent missed high-risk cases, but false positives also matter because they consume audit resources (Fawcett, 2006; Saito and Rehmsmeier, 2015; PCAOB, 2024b).

The fourth safeguard is interpretability. Model explanations should be understandable to audit professionals and should map to audit assertions or procedures. Feature importance, SHAP values, reason codes, and decile summaries can help, but they should be treated as explanations of model behavior rather than proof of causal fraud mechanisms (Lundberg and Lee, 2017; Ribeiro et al., 2016; Molnar, 2022).

The fifth safeguard is human oversight. Audit teams should be able to challenge model output, document overrides, and combine the score with qualitative evidence. Professional skepticism includes skepticism toward technology; the model should inform judgment, not constrain it (Nelson, 2009; Kokina and Davenport, 2017; IAASB, 2025).

The sixth safeguard is monitoring and recalibration. Fraud strategies, reporting environments, economic conditions, accounting standards, and client populations change over time. Monitoring should include data drift, calibration drift, performance drift, and user behavior. A model that performs well during development may become unreliable if the data distribution changes (Guo et al., 2017; Appelbaum et al., 2017; Moffitt et al., 2018).

## 9. Theoretical and Practical Contributions

The first contribution is conceptual. The paper frames machine learning as a risk-ranking and evidence-prioritization tool rather than as a replacement for audit judgment. This framing aligns machine learning with the audit risk model and professional standards because the auditor remains responsible for risk assessment, procedure design, and evidence evaluation (PCAOB, 2024a, 2024b; IAASB, 2025).

The second contribution is methodological. The paper demonstrates a full evaluation framework that goes beyond accuracy by including ROC-AUC, precision-recall AUC, balanced accuracy, F1 score, Brier score, calibration curves, confusion matrices, feature importance, and risk-decile lift. This is important because audit decisions depend on ranking, probability quality, threshold consequences, and actionability (Brier, 1950; Fawcett, 2006; Saito and Rehmsmeier, 2015; Guo et al., 2017).

The third contribution is practical. The GitHub package provides a reproducible structure with data, code, tables, figures, and a manuscript. The synthetic data make the package shareable, while the code is organized so that approved real data can replace the demonstration file later. This supports transparency without exposing confidential client information (Witten et al., 2016; Appelbaum et al., 2017; ACFE, 2024).

The fourth contribution is interdisciplinary. By citing adaptive-threshold machine learning such as DeepCut, the paper highlights a broader principle: models can be flexible while preserving interpretable decision structures. In audit, this principle motivates calibrated risk bands, reason codes, and threshold documentation rather than opaque scoring alone (Moussa et al., 2026; Lundberg and Lee, 2017; Molnar, 2022).

## 10. Limitations

The most important limitation is that the empirical dataset is synthetic. The demonstration shows the workflow, code, diagnostics, and reporting structure, but it does not provide empirical evidence about actual companies, actual audits, or actual fraud events. Journal submission should present the paper as a methodological demonstration unless approved real data are added before submission (Kohavi, 1995; Witten et al., 2016; ACFE, 2024).

A second limitation is label quality. Real fraud labels are imperfect because many frauds are never detected, enforcement outcomes may be delayed, and restatements may reflect error rather than fraud. A model trained on noisy labels may learn detection patterns rather than fraud patterns, which can bias risk assessment and validation (Dechow et al., 2011; Perols, 2011; West and Bhattacharya, 2016).

A third limitation is generalizability. A model trained on one population may not generalize to another. Public companies, private companies, insurers, banks, non-profit organizations, and multinational groups have different reporting environments and fraud risks. External validation is therefore essential before deployment (Kirkos et al., 2007; Ngai et al., 2011; PCAOB, 2024a).

A fourth limitation is interpretability. Feature importance and reason codes are useful, but they do not prove causality. Auditors should not treat explanation outputs as direct evidence of fraud. They should use explanations to guide inquiry, evidence collection, and professional review (Lundberg and Lee, 2017; Ribeiro et al., 2016; Molnar, 2022).

A fifth limitation is implementation risk. Even a well-validated model can be misused if auditors over-rely on the score, ignore low-score cases, or fail to document procedures. Governance is therefore not an optional add-on but a core requirement for responsible audit analytics (Brown-Liburd et al., 2015; Kokina and Davenport, 2017; IAASB, 2025).

## 11. Future Research

The next step is to replace the synthetic dataset with approved real data. Possible settings include public-company restatement data, enforcement releases, audit-deficiency data, internal-control weakness disclosures, journal-entry populations, or confidential engagement-level datasets. Each setting requires careful label definition, data-rights review, and confidentiality protection (Dechow et al., 2011; ACFE, 2024; PCAOB, 2024a).

Future work should compare random splits with chronological holdouts, firm-level holdouts, industry holdouts, and external validation samples. These designs are more informative than a single random split because they test whether the model generalizes to new periods, new clients, and new environments (Kohavi, 1995; Hastie et al., 2009; West and Bhattacharya, 2016).

Future research should also examine how auditors interact with model outputs. Experiments could test whether risk scores improve fraud brainstorming, procedure selection, evidence weighting, or documentation quality. Such studies would help determine when analytics strengthens professional skepticism and when it creates automation bias (Eining et al., 1997; Rose and Rose, 2003; Brown-Liburd et al., 2015).

Another direction is multimodal modeling. Audit evidence can include numeric ratios, journal-entry text, contracts, board minutes, emails, process logs, and disclosure narratives. Combining structured and textual data may improve risk assessment, but it also increases the need for explainability, privacy controls, and validation (Kogan et al., 2009; Loughran and McDonald, 2011; Appelbaum et al., 2017).

Finally, future work should develop audit-specific model-governance frameworks. General AI governance principles are useful, but audit has distinct requirements: evidence sufficiency, professional skepticism, documentation, partner review, regulatory inspection, independence, confidentiality, and legal accountability. An audit-specific framework should connect each model-control activity to these professional responsibilities (PCAOB, 2024a, 2024b; IAASB, 2025; COSO, 2013).

## 12. Conclusion

This paper presents a significantly expanded machine-learning framework for external audit fraud-risk assessment. The framework uses supervised learning to rank risk, compare models, evaluate calibration and threshold behavior, and translate predictions into audit-planning diagnostics. The paper emphasizes that machine learning should strengthen, not replace, professional skepticism and evidence-based auditing (PCAOB, 2024a, 2024b; IAASB, 2025).

The empirical demonstration shows how a reproducible package can combine data generation, model fitting, diagnostic figures, tables, and manuscript-ready documentation. Although the data are synthetic, the workflow is directly adaptable to approved real data. The strongest version of this work for journal submission would replace the synthetic dataset with a carefully governed real dataset while retaining the same validation, interpretability, and governance structure (Kohavi, 1995; Witten et al., 2016; Appelbaum et al., 2017).

The broader message is that audit analytics should be judged not only by predictive performance but also by calibration, interpretability, leakage resistance, procedure linkage, and documentation quality. A model that improves audit attention without weakening accountability can be valuable; a model that produces scores without evidence, explanation, or governance can be harmful. The submission-ready framework therefore treats machine learning as a disciplined support system within professional audit judgment (Bell and Carcello, 2000; Lundberg and Lee, 2017; Moussa et al., 2026).

## Data and Code Availability

The reproducibility package accompanying this manuscript contains a synthetic demonstration dataset, Python code for generating the data and figures, model-performance tables, diagnostic outputs, and the manuscript files. The synthetic dataset is included only for methodological demonstration and does not contain confidential client data, proprietary audit data, or real company fraud labels. If approved real data are later used, the public repository should include either an anonymized processed dataset or clear instructions for requesting access from the corresponding author, subject to legal and ethical restrictions (ACFE, 2024; Appelbaum et al., 2017; PCAOB, 2024a).

## References

- Albrecht, W. S., Albrecht, C. O., Albrecht, C. C., and Zimbelman, M. F. (2018). Fraud Examination (6th ed.). Cengage Learning.
- American Institute of Certified Public Accountants. (2020). AU-C Section 240: Consideration of Fraud in a Financial Statement Audit. AICPA Professional Standards.
- Appelbaum, D., Kogan, A., and Vasarhelyi, M. A. (2017). Big data and analytics in the modern audit engagement: Research needs. Auditing: A Journal of Practice and Theory, 36(4), 1-27.
- Association of Certified Fraud Examiners. (2024). Occupational Fraud 2024: A Report to the Nations. ACFE.
- Bell, T. B., and Carcello, J. V. (2000). A decision aid for assessing the likelihood of fraudulent financial reporting. Auditing: A Journal of Practice and Theory, 19(1), 169-184.
- Beneish, M. D. (1999). The detection of earnings manipulation. Financial Analysts Journal, 55(5), 24-36.
- Bolton, R. J., and Hand, D. J. (2002). Statistical fraud detection: A review. Statistical Science, 17(3), 235-255.
- Breiman, L. (2001). Random forests. Machine Learning, 45, 5-32.
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly Weather Review, 78(1), 1-3.
- Brown-Liburd, H., Issa, H., and Lombardi, D. (2015). Behavioral implications of big data's impact on audit judgment and decision making. Current Issues in Auditing, 9(2), A15-A36.
- Chen, H., Chiang, R. H. L., and Storey, V. C. (2012). Business intelligence and analytics: From big data to big impact. MIS Quarterly, 36(4), 1165-1188.
- Coderre, D. (2009). Computer-Aided Fraud Prevention and Detection: A Step-by-Step Guide. Wiley.
- Committee of Sponsoring Organizations of the Treadway Commission. (2013). Internal Control-Integrated Framework. COSO.
- Dechow, P. M., Ge, W., Larson, C. R., and Sloan, R. G. (2011). Predicting material accounting misstatements. Contemporary Accounting Research, 28(1), 17-82.
- Earley, C. E. (2015). Data analytics in auditing: Opportunities and challenges. Business Horizons, 58(5), 493-500.
- Eining, M. M., Jones, D. R., and Loebbecke, J. K. (1997). Reliance on decision aids: An examination of auditors' assessment of management fraud. Auditing: A Journal of Practice and Theory, 16(2), 1-19.
- Fawcett, T. (2006). An introduction to ROC analysis. Pattern Recognition Letters, 27(8), 861-874.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), 1189-1232.
- Goodfellow, I., Bengio, Y., and Courville, A. (2016). Deep Learning. MIT Press.
- Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning, 1321-1330.
- Hastie, T., Tibshirani, R., and Friedman, J. (2009). The Elements of Statistical Learning: Data Mining, Inference, and Prediction (2nd ed.). Springer.
- International Auditing and Assurance Standards Board. (2025). ISA 240 (Revised), The Auditor's Responsibilities Relating to Fraud in an Audit of Financial Statements. IAASB.
- International Auditing and Assurance Standards Board. (2025b). Basis for Conclusions: ISA 240 (Revised). IAASB.
- Issa, H., Sun, T., and Vasarhelyi, M. A. (2016). Research ideas for artificial intelligence in auditing: The formalization of audit and workforce supplementation. Journal of Emerging Technologies in Accounting, 13(2), 1-20.
- King, G., and Zeng, L. (2001). Logistic regression in rare events data. Political Analysis, 9(2), 137-163.
- Kirkos, E., Spathis, C., and Manolopoulos, Y. (2007). Data mining techniques for the detection of fraudulent financial statements. Expert Systems with Applications, 32(4), 995-1003.
- Kogan, S., Levin, D., Routledge, B. R., Sagi, J. S., and Smith, N. A. (2009). Predicting risk from financial reports with regression. Proceedings of Human Language Technologies: NAACL, 272-280.
- Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. Proceedings of the International Joint Conference on Artificial Intelligence, 1137-1145.
- Kokina, J., and Davenport, T. H. (2017). The emergence of artificial intelligence: How automation is changing auditing. Journal of Emerging Technologies in Accounting, 14(1), 115-122.
- Loughran, T., and McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. Journal of Finance, 66(1), 35-65.
- Lundberg, S. M., and Lee, S. I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.
- Moffitt, K. C., Rozario, A. M., and Vasarhelyi, M. A. (2018). Robotic process automation for auditing. Journal of Emerging Technologies in Accounting, 15(1), 1-10.
- Molnar, C. (2022). Interpretable Machine Learning (2nd ed.). Independently published.
- Moussa, M., Ratterman, C., Zhang, W., Zhe, S., and Sun, Y. (2026). DeepCut: Adaptive neural network thresholds for precipitation phase partitioning. Machine Learning: Earth, 2(1), 015009. https://doi.org/10.1088/3049-4753/ae5066.
- Nelson, M. W. (2009). A model and literature review of professional skepticism in auditing. Auditing: A Journal of Practice and Theory, 28(2), 1-34.
- Ngai, E. W. T., Hu, Y., Wong, Y. H., Chen, Y., and Sun, X. (2011). The application of data mining techniques in financial fraud detection: A classification framework and academic review of literature. Decision Support Systems, 50(3), 559-569.
- Niculescu-Mizil, A., and Caruana, R. (2005). Predicting good probabilities with supervised learning. Proceedings of the 22nd International Conference on Machine Learning, 625-632.
- Perols, J. (2011). Financial statement fraud detection: An analysis of statistical and machine learning algorithms. Auditing: A Journal of Practice and Theory, 30(2), 19-50.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. Advances in Large Margin Classifiers, 10(3), 61-74.
- Public Company Accounting Oversight Board. (2024a). AS 2110: Identifying and Assessing Risks of Material Misstatement. PCAOB Auditing Standards.
- Public Company Accounting Oversight Board. (2024b). AS 2401: Consideration of Fraud in a Financial Statement Audit. PCAOB Auditing Standards.
- Public Company Accounting Oversight Board. (2024c). AS 2301: The Auditor's Responses to the Risks of Material Misstatement. PCAOB Auditing Standards.
- Rezaee, Z. (2005). Causes, consequences, and deterrence of financial statement fraud. Critical Perspectives on Accounting, 16(3), 277-298.
- Ribeiro, M. T., Singh, S., and Guestrin, C. (2016). Why should I trust you? Explaining the predictions of any classifier. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 1135-1144.
- Rose, J. M., and Rose, A. M. (2003). The effects of fraud risk assessments and a risk analysis decision aid on auditors' evaluation of evidence and judgment. Accounting Forum, 27(3), 312-338.
- Saito, T., and Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLOS ONE, 10(3), e0118432.
- Vasarhelyi, M. A., Kogan, A., and Tuttle, B. M. (2015). Big data in accounting: An overview. Accounting Horizons, 29(2), 381-396.
- West, J., and Bhattacharya, M. (2016). Intelligent financial fraud detection: A comprehensive review. Computers and Security, 57, 47-66.
- Witten, I. H., Frank, E., Hall, M. A., and Pal, C. J. (2016). Data Mining: Practical Machine Learning Tools and Techniques (4th ed.). Morgan Kaufmann.