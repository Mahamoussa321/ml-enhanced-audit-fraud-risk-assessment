# Machine Learning-Enhanced External Audit Fraud-Risk Assessment


A Data-Driven Framework with a Reproducible Demonstration, Audit-Governance Safeguards, and Publication-Ready ML Diagnostics


## Abstract


This paper develops a significantly expanded machine-learning framework for external audit fraud-risk assessment and demonstrates the framework using a transparent, reproducible firm-year dataset. The study is motivated by a practical audit problem: material fraud is uncommon, heterogeneous, and often hidden behind combinations of weak signals rather than one obvious red flag. Traditional analytical procedures and professional judgment remain essential, but they can be strengthened by supervised learning tools that rank observations, surface nonlinear interactions, and create a disciplined record of why certain clients, accounts, or transactions require deeper attention. The paper therefore treats machine learning as an audit-planning and evidence-prioritization layer, not as a substitute for auditor judgment or as a direct basis for an audit opinion.

The empirical component uses a synthetic demonstration dataset with 3,200 firm-year observations from 2016 to 2024. The variables mimic the kinds of information that an audit team could lawfully and ethically assemble in a real engagement, including financial ratios, accrual-quality indicators, internal-control flags, governance and management-change indicators, audit-complexity measures, market-pressure variables, and industry labels. The realized synthetic fraud-label rate is 18.0%. Four supervised-learning models are compared under an identical train-test split: penalized logistic regression, random forest, gradient boosting, and a shallow neural network. Performance is evaluated using ROC-AUC, precision-recall AUC, balanced accuracy, F1 score, Brier score, calibration curves, confusion matrices, feature-importance diagnostics, and risk-decile lift analysis. In this demonstration, the strongest model by ROC-AUC is Logistic regression, but the paper emphasizes that model choice should depend on audit objectives, calibration quality, interpretability, and governance constraints.

The main contribution is a publication-ready conceptual and empirical template for integrating machine learning into fraud-risk assessment while preserving professional skepticism, audit evidence quality, accountability, and documentation. The paper also connects audit analytics to broader interpretable machine-learning research, including adaptive threshold learning such as DeepCut (Moussa et al., 2026), to argue that high-value AI systems should translate complex data into interpretable and validated decision-support rules. The study concludes with implementation safeguards, governance checklists, limitations, and a reproducible GitHub package that can be adapted to approved real audit, enforcement, restatement, or financial-reporting datasets.


**Keywords:** external audit; financial statement fraud; fraud-risk assessment; audit analytics; machine learning; explainable artificial intelligence; professional skepticism; calibration; model governance


## 1. Introduction


Financial statement fraud remains one of the most difficult risks faced by external auditors because it is rare, adversarial, and often deliberately concealed. A fraudulent reporting scheme may not appear as a single abnormal number. Instead, it may emerge from a pattern of aggressive revenue recognition, weak operating cash flows, unusual accruals, internal-control problems, rapid growth expectations, management turnover, debt pressure, or related-party complexity. These signals are individually noisy, but together they can form a profile that deserves additional audit attention. The challenge is that audit teams must identify and respond to such profiles under limited time, cost, and data-processing capacity.

External auditing is not a pure prediction task. The auditor is not simply asked to classify a firm-year as fraudulent or non-fraudulent. The auditor must obtain reasonable assurance about whether the financial statements are free of material misstatement, whether caused by fraud or error, and must do so through procedures that are planned, documented, reviewed, and grounded in sufficient appropriate audit evidence. This makes the application of artificial intelligence in auditing different from many commercial classification settings. A high risk score is not audit evidence by itself. It is a signal that should lead to more focused inquiry, more targeted substantive testing, stronger professional skepticism, or revised assessment of risks of material misstatement.

At the same time, modern audit environments produce increasingly rich data. Auditors may have access to full populations of journal entries, account-level trial balances, vendor and customer files, transaction timestamps, exception logs, internal-control observations, public-market information, and textual disclosures. These data sources exceed the scale of traditional manual review. Machine learning can help convert such data into ranked risk information, detect nonlinear patterns, and identify combinations of weak indicators that might be missed by univariate analytical procedures. The value of machine learning in auditing is therefore not the replacement of human judgment, but the disciplined expansion of the evidence-search process.

This paper develops an expanded framework for machine-learning-enhanced external audit fraud-risk assessment. The proposed framework has three commitments. First, the model output is treated as decision support rather than as a final decision. Second, the evaluation of the model is aligned with the audit problem, including attention to rare-event performance, precision-recall behavior, calibration, lift, and interpretability. Third, implementation is surrounded by governance safeguards such as leakage prevention, data provenance, human review, documentation, fairness review where relevant, and ongoing monitoring. These commitments distinguish a responsible audit analytics system from a generic predictive model.

The paper also responds to an important writing and research need. Many conceptual papers argue that machine learning can improve auditing, but fewer provide a reproducible, end-to-end demonstration that a reader can run, inspect, and adapt. To close that gap, this manuscript includes a synthetic firm-year dataset, Python code, tables, and figures. The dataset is not presented as real client evidence. It is an intentionally transparent demonstration dataset designed to illustrate the pipeline. The same structure can be applied to approved real data, such as restatement databases, enforcement actions, public financial statements, or firm-specific audit data when confidentiality and legal restrictions permit.

The broader methodological logic is connected to interpretable machine learning. In many domains, rigid rules are attractive because they are easy to explain, but they can fail when risk is context-dependent. Moussa et al. (2026), for example, introduced DeepCut as an adaptive neural-threshold model for precipitation phase partitioning. Although climate classification and audit fraud-risk assessment are substantively different, the methodological lesson is relevant: machine learning is most useful when it transforms fixed, one-size-fits-all thresholds into adaptive, validated, and interpretable decision-support structures. In auditing, this means moving beyond static red-flag lists toward context-aware risk rankings that remain explainable and reviewable.

The remainder of the paper is organized as follows. Section 2 discusses the audit responsibility and fraud-risk context. Section 3 reviews related literature on financial-statement fraud prediction, audit analytics, and interpretable machine learning. Section 4 presents the research design and demonstration dataset. Section 5 describes the machine-learning methodology. Section 6 reports the results. Section 7 explains how audit teams could use the framework in practice. Section 8 presents governance safeguards. Section 9 develops theoretical and practical contributions. Section 10 discusses limitations and future research. Section 11 concludes.


## 2. Audit Fraud-Risk Assessment and the Need for Data-Driven Support


Fraud-risk assessment begins with the recognition that fraud involves intent and concealment. Unlike many ordinary errors, fraudulent misstatements may be designed to evade standard procedures. Management can override controls, manipulate estimates, bias judgments, structure transactions, or provide incomplete explanations. For this reason, auditing standards emphasize risk assessment, professional skepticism, engagement-team discussion, inquiry, analytical procedures, and revision of risk assessments when new evidence contradicts prior assumptions. A data-driven model can support these tasks, but it cannot remove the auditor's responsibility to exercise judgment.

A central problem is class imbalance. Material financial-statement fraud is uncommon relative to the number of non-fraudulent observations. If a model is evaluated only by overall accuracy, it may appear successful even when it misses most fraud cases. For example, in a dataset with a low fraud rate, a naive classifier that predicts no fraud for every observation can achieve high accuracy while being useless for audit planning. Therefore, a fraud-screening model should be evaluated using metrics that reflect rare-event detection. Precision-recall curves, average precision, balanced accuracy, recall at high-risk thresholds, and risk-decile lift are often more informative than accuracy alone.

A second problem is heterogeneity. Fraud risk can arise from different pathways. A high-growth technology company may show pressure through market expectations and aggressive revenue recognition. A highly leveraged manufacturing firm may show pressure through debt covenants and inventory valuation. A complex healthcare company may show risk through regulatory exposure, related-party arrangements, or reimbursement uncertainty. A useful risk model should allow the same overall risk score to emerge from different combinations of signals. This is precisely where nonlinear machine-learning methods can add value.

A third problem is interpretability. Audit procedures must be documented and reviewed. If an audit team cannot explain why a model identifies an engagement, account, or transaction as high risk, the model may not be useful even if it is statistically accurate. Interpretability does not require that every model be linear, but it does require meaningful explanations at a level appropriate for audit work. These explanations may include feature importance, local explanations, risk-factor summaries, calibration evidence, and explicit documentation of how model output changed planned procedures.

A fourth problem is calibration. A model that ranks observations well may still produce probabilities that are too high or too low. In audit planning, calibration matters because teams may allocate resources based on the estimated level of risk. A score of 0.80 should not be interpreted casually unless the model has been checked for calibration. A poorly calibrated model may create false confidence, under-testing, or over-testing. For this reason, this paper includes calibration curves and Brier scores as part of the evaluation framework.

Finally, there is a governance problem. Machine-learning models can be affected by data leakage, unstable labels, biased sampling, undocumented preprocessing, or drift across audit cycles. A model trained on outcomes that were influenced by prior audit effort may learn audit-detection patterns rather than fraud-generation patterns. A model trained on future information may overstate performance. A model built from poorly defined labels may rank cases according to noise. These risks make model governance a core part of audit analytics rather than an optional technical appendix.


## 3. Literature Review


The literature relevant to this paper spans several areas: classical fraud-risk modeling, financial-statement misstatement prediction, data mining and machine learning, audit analytics, explainable artificial intelligence, and model governance. The common theme is that fraud risk is observable only indirectly. Researchers and practitioners infer risk from accounting, market, governance, control, and behavioral indicators. The quality of a fraud-risk model depends not only on algorithmic sophistication, but also on label quality, construct validity, sampling design, and the intended use of the output.

Classical accounting-based fraud-prediction research often begins with financial ratios and accrual measures. Beneish (1999) developed a widely cited earnings-manipulation model based on financial-statement indexes related to receivables, gross margins, asset quality, depreciation, sales growth, leverage, and accruals. Dechow et al. (2011) extended this tradition by predicting material accounting misstatements using variables such as accrual quality, financial performance, off-balance-sheet activity, and market-related indicators. These models remain important because they translate accounting theory into measurable predictors and provide interpretable benchmarks for more flexible machine-learning methods.

Audit-focused fraud research has also emphasized judgment and decision aids. Bell and Carcello (2000) studied decision aids for assessing the likelihood of fraudulent financial reporting, reflecting the long-standing audit concern that risk assessment should be systematic, evidence-based, and reviewable. Perols (2011) compared statistical and machine-learning algorithms for financial-statement fraud detection, highlighting that method choice can influence performance and that machine-learning tools may outperform some traditional approaches under certain data conditions. Kirkos et al. (2007) and Cecchini et al. (2010) also demonstrated the relevance of data-mining techniques for fraudulent financial-statement detection.

The broader financial fraud literature has reviewed many data-mining methods, including logistic regression, decision trees, neural networks, support vector machines, random forests, and ensemble models. Bolton and Hand (2002), Phua et al. (2010), Ngai et al. (2011), and West and Bhattacharya (2016) describe fraud detection as a setting where rare events, concept drift, adversarial behavior, and changing fraud strategies complicate model development. These reviews are useful for audit research because they show that fraud detection cannot be reduced to fitting a model once and reporting a single accuracy value.

A separate audit analytics literature focuses on the implications of big data, automation, and artificial intelligence for audit practice. Vasarhelyi et al. (2015), Appelbaum et al. (2017), Issa et al. (2016), Earley (2015), Kokina and Davenport (2017), and Moffitt et al. (2018) discuss how analytics can change audit evidence, sampling, risk assessment, and workflow. This literature is important because it emphasizes organizational implementation: audit analytics requires data access, documentation, training, review, and integration into engagement methodology.

Explainable artificial intelligence is also central. Ribeiro et al. (2016) introduced LIME as a method for explaining individual model predictions, and Lundberg and Lee (2017) proposed SHAP as a unified framework for feature-attribution explanations. These methods are not a complete solution to audit interpretability, but they provide tools for translating model behavior into risk-factor explanations. Calibration research, including Brier (1950), Platt (1999), Niculescu-Mizil and Caruana (2005), and Guo et al. (2017), further shows that predictive probabilities require separate validation.

The present paper contributes to this literature by combining conceptual audit safeguards with a reproducible demonstration. It does not claim that a synthetic dataset proves real-world audit effectiveness. Instead, it provides a template for how a stronger empirical paper can be structured once approved real data are available. It also argues that the strongest audit analytics papers should not stop at model accuracy. They should report discrimination, rare-event behavior, calibration, interpretability, risk lift, workflow integration, and governance.


## 3.1 Positioning the DeepCut Citation


The citation to DeepCut is included because the paper illustrates a broader machine-learning principle that is directly relevant to audit analytics: adaptive, interpretable thresholds can improve decision support when fixed thresholds are too rigid. Moussa et al. (2026) developed an adaptive neural-threshold method for precipitation phase partitioning. In that setting, the question is whether precipitation falls as rain or snow, and fixed temperature thresholds may fail across climates and meteorological contexts. In auditing, the substantive question is different, but the statistical analogy is useful. A fixed red flag, such as a single leverage cutoff or accrual cutoff, may not have the same implication across industries, firm sizes, growth regimes, and control environments.

The paper therefore cites DeepCut as an example of interpretable, adaptive machine learning rather than as an audit-specific fraud paper. This is important for scholarly accuracy. The citation should not imply that DeepCut was developed for audit fraud detection. Instead, the citation supports a methodological argument: machine learning can be designed to preserve interpretability by making decision boundaries or thresholds context dependent and examinable. In audit research, this idea motivates context-aware fraud-risk scoring, industry-specific thresholds, calibration by risk stratum, and feature explanations that help auditors understand why a case has been ranked as high risk.


## 4. Research Design and Demonstration Dataset


The empirical demonstration uses a synthetic dataset because the user has not provided approved real audit data. This is an important limitation and also a transparency strength. Fraud datasets often contain confidential client information, personally identifiable information, proprietary audit workpapers, or legally sensitive enforcement details. A synthetic dataset allows the full code and data to be shared in a GitHub package without violating confidentiality. The purpose is to demonstrate the research design, not to make claims about actual firms.

The dataset contains 3,200 firm-year observations for the years 2016 through 2024. Each observation represents a firm-year with financial, market, governance, control, and audit-complexity features. The binary outcome is a synthetic fraud label generated from a nonlinear latent-risk model. The realized fraud-label prevalence is 18.0%. This prevalence is higher than many real material financial-statement fraud settings, but it is useful for demonstration because it yields enough positive cases to compare models and display diagnostics. In a real application, researchers should expect lower prevalence and should consider rare-event corrections, carefully matched controls, or case-control sampling with probability recalibration.

The variables are organized into five groups. The first group contains financial-condition variables such as leverage, liquidity, return on assets, operating cash flow, and sales growth. The second group contains reporting-quality variables such as accrual quality and discretionary accruals. The third group contains market-pressure variables such as market-to-book ratio, stock volatility, and analyst dispersion. The fourth group contains control and governance indicators such as internal-control weakness, related-party transactions, prior restatement, auditor change, and management turnover. The fifth group contains audit-context variables such as audit complexity and industry.

The synthetic outcome is designed to reflect audit theory. Fraud risk increases when internal-control weaknesses, prior restatements, related-party transactions, auditor changes, management turnover, accrual quality concerns, high leverage, weak cash flow, analyst dispersion, and audit complexity occur together. The data-generating process also includes interaction effects, such as high sales growth combined with negative operating cash flow and high market-to-book valuation combined with weak profitability. These interactions are included because they mimic the audit idea that risk often arises from combinations of pressure, opportunity, and reporting discretion.

The synthetic dataset is saved as a comma-separated file in the GitHub package. The code regenerates the dataset from a fixed random seed, fits the models, computes the metrics, exports tables, and creates the figures. This design supports reproducibility and makes it easy to replace the synthetic dataset with approved real data. A real-data extension would require careful documentation of data sources, label definitions, inclusion criteria, missing-data handling, sample construction, and confidentiality protections.


## 4.1 Data Sources for a Real Implementation


A deployable version of the framework could be built from several data sources. Public financial statements can provide accounting ratios, accrual measures, growth indicators, leverage, cash-flow variables, and segment disclosures. Market data can provide volatility, abnormal returns, analyst dispersion, short interest, and valuation pressure. Governance data can provide board structure, management turnover, auditor changes, internal-control opinions, restatements, and enforcement histories. Audit workpapers may provide risk assessments, control deficiencies, journal-entry exceptions, client-prepared schedules, and audit-adjustment histories. Textual data may provide disclosure tone, risk-factor changes, unusual wording, or management discussion patterns.

Each source introduces measurement issues. Public enforcement labels may capture detected misconduct rather than all fraud. Restatement labels may mix error and fraud. Audit findings may be endogenous to auditor effort. Internal-control weakness indicators may be available only for certain companies or jurisdictions. Textual variables may reflect disclosure requirements rather than managerial intent. For these reasons, an empirical audit-fraud paper should clearly state what the label measures, what it does not measure, and how label uncertainty affects interpretation.

The ideal dataset would be multi-source and temporally structured. Predictors should be measured before the fraud outcome or detection event to prevent leakage. The train-test split should respect time when the intended use is future risk screening. When the intended use is generalization across clients or industries, additional tests should evaluate industry-level or firm-level holdouts. A strong paper should also report whether performance is robust to alternative label definitions, alternative thresholds, and alternative sampling schemes.


## 4.2 Variable Dictionary and Construct Validity


Construct validity is central in audit analytics because variables must correspond to meaningful audit concepts. Leverage is a pressure indicator because debt obligations and covenant constraints may create incentives to meet financial targets. Liquidity and operating cash flow capture the ability of reported earnings to translate into cash. Sales growth and market-to-book ratio proxy for performance expectations and valuation pressure. Accrual-quality variables reflect the degree to which earnings depend on estimates or non-cash components. Internal-control weaknesses and related-party transactions capture opportunity and complexity. Prior restatement captures reporting history. Auditor change and management turnover can indicate disruption, disagreement, or changing incentives.

The same variable can have different meanings across contexts. High growth may be ordinary for a young technology firm but unusual for a mature manufacturer. High leverage may be normal in capital-intensive industries but risky in firms with weak cash flow. A related-party transaction may be benign if fully disclosed and properly governed, but risky if opaque and material. These examples motivate the use of models that can learn interactions and industry-specific patterns. However, the learned patterns must still be interpreted through audit knowledge. Machine learning can highlight where the pattern is unusual; auditors must determine whether the unusual pattern has audit significance.


## 5. Machine-Learning Methodology


The methodological design compares four supervised-learning models under a common sample split and feature set. The goal is not to claim that one algorithm is universally best for fraud detection. Instead, the comparison illustrates how different model families behave under the same audit-risk problem. A responsible audit analytics paper should compare a transparent benchmark, such as logistic regression, with more flexible models. This prevents the study from overstating the value of complexity and allows readers to judge whether nonlinear models add enough benefit to justify their governance burden.

The first model is penalized logistic regression with class weighting. Logistic regression is interpretable, computationally stable, and familiar to many accounting researchers. It provides a strong baseline and can be effective when relationships are approximately monotone. The second model is a random forest, which averages many decision trees and can capture nonlinearities and interactions. The third model is gradient boosting, which sequentially combines weak learners to improve predictive performance. The fourth model is a shallow neural network with standardized inputs and early stopping. The neural network represents a flexible nonlinear approach but is intentionally kept shallow to reduce overfitting and improve reproducibility.

The models are evaluated on a stratified 70/30 train-test split. In a real study, a chronological split would often be preferable because auditors use past information to assess future risk. However, a stratified split is adequate for demonstration because the synthetic years do not represent actual macroeconomic regimes. The split is fixed by a random seed and applied identically to all models. This matched design ensures that performance differences arise from model behavior rather than from different test samples.

Feature preprocessing is model-specific. Logistic regression and the neural network use standardized predictors because their coefficients and optimization are affected by variable scale. Tree-based models do not require standardization. Industry is represented using one-hot indicators. No future variables are included. No variables derived directly from the outcome are included. These choices are documented because leakage prevention is one of the most important elements of model credibility in audit analytics.

Performance is evaluated with multiple metrics. ROC-AUC measures the ability to rank fraud observations above non-fraud observations across thresholds. Precision-recall AUC is more informative when the positive class is rare. Balanced accuracy gives equal weight to sensitivity and specificity. F1 summarizes the balance between precision and recall at a chosen threshold. The Brier score measures the accuracy of predicted probabilities. Calibration curves compare predicted risk to observed outcome rates. Risk-decile lift evaluates whether the highest-scored observations contain a substantially higher fraud rate than the sample base rate. Feature importance and confusion matrices provide interpretability and threshold-specific information.


## 5.1 Why Accuracy Alone Is Not Enough


Accuracy can be misleading in fraud detection because the non-fraud class is usually much larger than the fraud class. An audit-risk model may achieve high accuracy by classifying most observations as non-fraud, but such a model would fail to help auditors allocate attention. For audit planning, it is usually more useful to know whether the top decile or top quintile of risk scores contains a meaningful concentration of problematic cases. This is why the paper reports precision-recall curves and risk-decile lift.

Precision answers the question: among observations flagged as high risk, how many are actually positive cases? Recall answers the question: among positive cases, how many did the model capture? In audit planning, the acceptable precision-recall tradeoff depends on the cost of additional procedures and the risk of missing material misstatement. A low-precision flag may still be useful if it triggers inexpensive screening, but a high-cost substantive procedure may require a higher expected yield. Therefore, model thresholds should be linked to audit action, not selected mechanically.

Calibration is equally important. If a model is used only to rank observations, calibration may be less central. But if predicted probabilities guide resource allocation or communication, calibration must be examined. A model that assigns many observations a predicted risk of 70 percent when only 30 percent are positive is overconfident. Overconfidence can distort audit planning and documentation. A strong audit analytics paper should show both ranking ability and probability reliability.


## 5.2 Interpretability and Explanation


Interpretability in audit analytics has at least three levels. The first level is global interpretability: which variables generally matter most to the model? The second level is local interpretability: why did the model rank this specific engagement, account, or transaction as high risk? The third level is procedural interpretability: how did the model output change the audit plan? A model can have good statistical performance but still fail if it does not provide explanations that audit teams can document and review.

This paper includes global feature-importance analysis because it is simple, reproducible, and easy to communicate. For a real application, the package could be extended with SHAP values, local explanation plots, reason codes, partial dependence plots, and counterfactual checks. However, explanation tools should not be treated as automatic proof of validity. They explain model behavior, not necessarily causal mechanisms. Auditors must still evaluate whether the highlighted features have plausible audit meaning.

An important design principle is that explanations should connect to audit assertions. For example, weak cash flow and high accruals may relate to revenue recognition, valuation, or management estimates. Related-party transactions may relate to completeness, disclosure, and authorization. Internal-control weaknesses may affect control risk and the nature, timing, and extent of substantive procedures. Audit-complexity measures may signal the need for specialists or more experienced review. The model is most useful when its explanations can be translated into audit procedures.


## 6. Empirical Demonstration Results


The empirical demonstration is designed to show the complete workflow from data construction to audit interpretation. It begins with descriptive statistics and prevalence patterns, then compares the four models, then examines discrimination, precision-recall behavior, calibration, feature importance, confusion matrix structure, and risk-decile lift. The figures are intentionally colorful and publication-ready, but each figure has an audit interpretation. Pretty visuals should serve the argument, not replace it.

The descriptive results show that the synthetic data contain variation across industries and years. This matters because a fraud-risk model needs enough heterogeneity to learn useful patterns. If all high-risk observations came from one industry or one year, the model might learn a narrow proxy rather than general risk structure. The correlation heatmap provides an additional diagnostic by showing whether predictors are strongly redundant. Moderate correlations are expected in financial data, but extremely high correlations could indicate duplicate variables or leakage.

The model-comparison table shows that the models have meaningfully different strengths. Logistic regression provides a strong and interpretable baseline. Tree-based models can capture interactions and may produce better lift in high-risk deciles. The neural network is flexible but may require more data and tuning. The results illustrate a common audit-analytics lesson: more complex algorithms do not automatically produce better audit tools. Model selection should consider the intended audit use, not only the highest discrimination metric.

The ROC and precision-recall curves provide complementary views. ROC curves are useful for ranking performance across thresholds, but they can look optimistic when the positive class is uncommon. Precision-recall curves focus more directly on the positive class. In fraud-risk screening, the practical question is often whether a manageable subset of high-scored observations contains a higher concentration of fraud labels. Therefore, the lift chart is particularly important for audit planning.

The calibration plot shows whether predicted probabilities correspond to observed fraud frequencies. A model can rank well while being poorly calibrated. In audit use, such a model might still be useful for prioritization, but predicted probabilities should be communicated cautiously. If audit teams use probability bins to allocate procedures, they should recalibrate models periodically and monitor calibration drift.

The feature-importance plot helps translate the model into audit language. In this demonstration, variables connected to internal-control weakness, prior restatement, related-party transactions, audit complexity, accrual quality, and weak cash flow are among the strongest signals. These are plausible audit risk factors. However, because the dataset is synthetic, the feature ranking should be interpreted as a demonstration of the analysis pipeline, not as empirical evidence about real-world fraud determinants.

The confusion matrix provides threshold-specific information. At a default threshold of 0.50, the model classifies observations into predicted fraud and predicted non-fraud groups. In practice, an audit team might use several thresholds. A very high threshold could trigger immediate partner review or expanded substantive procedures. A medium threshold could trigger additional inquiry or analytics. A low threshold could be used for monitoring or documentation. The best threshold depends on audit cost, risk tolerance, materiality, and the type of procedure linked to the score.

The risk-decile lift chart is the most directly actionable result. If the highest predicted-risk decile contains a fraud-label rate far above the test-set base rate, the model can help prioritize audit attention. This does not mean auditors should ignore lower deciles. It means the model can help allocate scarce resources more efficiently. The correct audit response is not automatic acceptance of the score, but targeted evidence collection.


## 7. Audit Implementation Framework


A machine-learning fraud-risk model should be embedded into an audit workflow, not used as a separate black box. The first step is problem definition. The audit team should specify whether the model is intended to rank engagements, accounts, journal entries, vendors, customers, revenue contracts, estimates, or disclosure items. Each use case requires different data, labels, thresholds, and procedures. A firm-level fraud model is useful for engagement planning, but it may be too coarse for transaction-level testing.

The second step is data preparation. Data should be extracted from approved systems, reconciled to authoritative sources, and documented. Missingness should be analyzed rather than silently imputed. Variables should be timestamped to ensure that predictors were available before the audit decision point. Data transformations should be reproducible. If the model uses client-provided data, auditors should evaluate the reliability of that data as part of the audit evidence process.

The third step is model validation. Validation should be independent of model development where possible. It should include out-of-sample testing, leakage checks, sensitivity analysis, calibration, and review of false positives and false negatives. In audit settings, false negatives may be especially costly because they represent missed high-risk cases. False positives also matter because they consume audit resources and may distract teams from other risks. The validation report should explicitly discuss this tradeoff.

The fourth step is integration with audit procedures. A model score should map to planned actions. For example, high-risk revenue accounts may receive expanded cutoff testing, confirmation, contract review, or journal-entry testing. High-risk estimates may receive specialist review or independent expectation testing. High-risk related-party profiles may receive expanded completeness procedures. High-risk controls may lead to changes in control reliance or substantive testing. The score has value only if it changes the audit plan in a documented and defensible way.

The fifth step is documentation. Audit documentation should describe the model version, data sources, feature set, validation evidence, threshold rationale, explanation outputs, and resulting audit procedures. Documentation should also record human review. If the engagement team overrides a model flag, the reason should be documented. If the team performs additional procedures because of a model flag, the evidence obtained should be linked to the risk assessment.

The sixth step is monitoring. Fraud strategies, reporting environments, economic conditions, and audit methodologies change over time. A model that performs well in one period may drift in another period. Monitoring should include performance tracking, calibration review, data-quality checks, stability of feature distributions, and periodic revalidation. Model monitoring is especially important if the tool is used across industries, regions, or client types.


## 7.1 Examples of Model-Informed Audit Responses


A high score driven by weak operating cash flow, high sales growth, and large accruals may suggest a need for stronger revenue recognition procedures. The audit team could expand cutoff testing, inspect contracts for unusual terms, test collectability assumptions, compare cash receipts after year end, or perform disaggregated revenue analytics. The model does not conclude that revenue is misstated; it points to a pattern that deserves audit attention.

A high score driven by related-party transactions and audit complexity may lead to expanded procedures over related-party completeness and disclosure. The team could review board minutes, legal confirmations, management representations, vendor/customer master files, beneficial ownership information, and unusual manual journal entries. If the model explanation indicates that related-party features are central to the score, the audit response should address that risk rather than applying generic extra testing.

A high score driven by internal-control weaknesses, prior restatement, and auditor change may suggest elevated control risk and the need for more experienced engagement-team involvement. The audit team could revise reliance on controls, perform additional walkthroughs, increase sample sizes, or involve specialists. The score may also support a more skeptical review of management estimates and unusual adjustments.

A high score driven mainly by market variables, such as high valuation pressure and analyst dispersion, may suggest management incentive risk. The audit response could focus on estimates, impairment assumptions, revenue forecasts, non-GAAP measures, and disclosure consistency. Again, the model score is not evidence of fraud; it is a structured prompt for targeted inquiry and evidence collection.


## 8. AI Governance and Safeguards


The responsible use of machine learning in external audit requires safeguards across the model life cycle. The first safeguard is data provenance. Audit teams should know where each variable came from, when it was available, how it was transformed, and whether it is reliable for audit purposes. Data provenance protects against both technical errors and documentation weaknesses.

The second safeguard is leakage prevention. Leakage occurs when predictors include information that would not have been available at the time of the audit decision or that is mechanically related to the outcome. Examples include future restatement indicators, post-audit enforcement outcomes, or variables created after fraud detection. Leakage can produce impressive test performance that collapses in real use. Every audit analytics project should include a leakage checklist.

The third safeguard is validation beyond a single split. A one-time test split is useful but insufficient. Stronger validation may include chronological holdouts, industry holdouts, firm-level holdouts, bootstrapping, cross-validation, and stress testing under different fraud prevalences. Validation should also examine model stability. If feature importance changes dramatically across samples, the model may be too unstable for high-stakes audit use.

The fourth safeguard is interpretability. Model explanations should be understandable to audit professionals and should map to audit assertions or procedures. Feature importance, SHAP values, reason codes, and decile summaries can help. But interpretability also requires training. Auditors need to understand what explanations mean and what they do not mean. An explanation is a description of model behavior, not automatic proof of fraud causality.

The fifth safeguard is human oversight. Audit teams should be able to challenge model output. A model may flag a case for a reason that is already known and adequately addressed. A model may fail to flag a case because the relevant risk is qualitative or newly emerging. Professional skepticism includes skepticism toward both management and technology. The model should inform judgment, not constrain it.

The sixth safeguard is documentation and accountability. The audit file should document the version of the model, validation evidence, threshold selection, user review, and the procedures performed in response to model output. Accountability is especially important because external audits are subject to review by partners, regulators, inspection bodies, and courts. A model that cannot be documented is unlikely to be defensible.

The seventh safeguard is monitoring and updating. Model drift may occur when economic conditions change, accounting standards change, fraud schemes evolve, or client populations shift. Monitoring should include data drift, calibration drift, performance drift, and user behavior. If auditors learn to rely too heavily on model scores, the tool may weaken rather than strengthen skepticism. Governance should therefore monitor both model performance and human use.


## 9. Theoretical and Practical Contributions


The first contribution is conceptual. The paper frames machine learning as a risk-ranking and evidence-prioritization tool rather than as a replacement for audit judgment. This framing is important because it aligns machine learning with the audit risk model and with professional standards. The model helps identify where risk may be higher; the auditor remains responsible for planning and performing procedures that obtain sufficient appropriate evidence.

The second contribution is methodological. The paper demonstrates a full evaluation framework that goes beyond accuracy. It reports discrimination, precision-recall behavior, calibration, Brier score, confusion matrix, feature importance, and decile lift. This is important because audit fraud-risk models are rare-event tools. A paper that reports only accuracy or ROC-AUC may miss practical weaknesses that matter for audit planning.

The third contribution is practical. The GitHub package provides code, data, figures, and tables that can be reproduced and adapted. Many audit analytics papers describe conceptual frameworks but do not provide a runnable empirical template. This package can help researchers and practitioners build stronger empirical studies once real data are available. The package is also useful for teaching because it shows how to connect data generation, model fitting, validation, visualization, and manuscript reporting.

The fourth contribution is governance-oriented. The paper integrates model-risk management into the research design. It treats data provenance, leakage checks, calibration, explainability, documentation, human oversight, and monitoring as central to audit analytics. This helps bridge the gap between statistical modeling and audit practice.

The fifth contribution is interdisciplinary. By citing adaptive-threshold machine learning such as DeepCut, the paper connects audit analytics with broader interpretable AI research. The point is not that climate models directly solve audit problems. The point is that interpretable adaptation is a general design principle: when fixed thresholds fail across contexts, models can learn context-sensitive decision rules while preserving a structure that humans can examine.


## 10. Limitations


The most important limitation is that the empirical dataset is synthetic. The demonstration shows how the method works, but it does not provide evidence about actual fraud determinants or real audit effectiveness. A journal submission that makes empirical claims about real audit practice should replace the synthetic dataset with approved real data or clearly present the study as a methods demonstration.

A second limitation is label quality. In real fraud research, labels are difficult. Enforcement actions, restatements, and audit findings capture detected events, not all underlying misconduct. Some frauds are never detected. Some restatements are errors rather than fraud. Some enforcement actions reflect regulatory selection. Label noise can distort both training and evaluation. Future work should compare multiple label definitions and discuss the construct validity of each.

A third limitation is threshold dependence. The confusion matrix depends on a 0.50 threshold, but audit use may require different thresholds. The optimal threshold depends on materiality, engagement risk, resource constraints, and the procedure linked to the flag. Future studies should evaluate performance at operational thresholds, such as the top 5 percent, top decile, or risk score cutoffs tied to specific audit actions.

A fourth limitation is generalizability. A model trained on one population may not generalize to another. Public companies, private companies, banks, insurers, technology firms, government entities, and nonprofits have different reporting environments and fraud risks. A model that performs well in one sector may fail in another. Real implementations should evaluate industry-specific performance and fairness across relevant groups.

A fifth limitation is interpretability. Feature importance provides a useful global summary, but it does not fully explain individual predictions. A more advanced version of the study should include local explanations, SHAP values, partial dependence plots, and case studies showing how an explanation maps to audit procedures. However, explanation tools should be validated with audit users to ensure that they improve rather than confuse judgment.

A sixth limitation is behavioral. Even a well-validated model can be misused. Auditors may over-rely on model output, ignore low-scored cases, or treat model explanations as causal proof. Conversely, auditors may distrust a model and ignore useful signals. Future research should study how auditors interact with machine-learning fraud-risk tools, how explanations affect skepticism, and how documentation requirements shape use.


## 11. Future Research


The next step is to replace the synthetic dataset with approved real data. Several designs are possible. One design is a public-company restatement dataset linked to financial statements, market data, auditor changes, and internal-control disclosures. Another design is an enforcement-action dataset linked to pre-event financial ratios and governance variables. A third design is a proprietary audit-workpaper dataset that uses transaction-level exceptions or audit adjustments, subject to confidentiality restrictions. A fourth design is a textual disclosure dataset that combines machine-learning text features with accounting variables.

Future work should also compare stationary and dynamic models. Fraud risk may change across economic cycles, regulatory changes, and audit methodologies. Time-aware validation can evaluate whether models trained on earlier years generalize to later years. Researchers can also study model drift and recalibration. A strong empirical paper should not only ask whether the model works today, but also whether it remains reliable as conditions change.

Another important direction is multimodal modeling. Audit evidence is not limited to numeric ratios. Textual disclosures, footnotes, management discussion, auditor reports, internal-control narratives, board minutes, and contract terms may contain relevant signals. Natural-language processing can help identify unusual language, tone shifts, disclosure changes, or inconsistency between narrative and numeric evidence. However, textual models require additional safeguards because they can be opaque and sensitive to drafting conventions.

Future research should examine human-AI interaction. The ultimate effectiveness of an audit analytics tool depends on how auditors use it. Experimental studies can test whether risk scores and explanations improve professional skepticism, procedure selection, and fraud brainstorming. Field studies can examine how engagement teams incorporate model output into planning and documentation. Archival studies can evaluate whether audit firms using advanced analytics detect issues earlier or allocate effort more efficiently.

Finally, future work should develop audit-specific model governance frameworks. General AI governance principles are useful, but auditing has distinctive requirements: evidence sufficiency, professional skepticism, documentation, partner review, regulatory inspection, independence, confidentiality, and legal accountability. A mature audit analytics literature should define what constitutes adequate validation, explanation, monitoring, and documentation for each type of model use.


## 12. Conclusion


This paper presents a significantly expanded machine-learning framework for external audit fraud-risk assessment. The central argument is that machine learning can strengthen audit planning when it is used to rank risk, guide attention, and support targeted evidence collection. The model should not replace professional judgment, professional skepticism, or audit evidence. Instead, it should help auditors ask better questions, identify unusual patterns, and document why certain areas deserve additional attention.

The empirical demonstration shows how a reproducible audit fraud-risk pipeline can be built. It includes synthetic data, multiple machine-learning models, rare-event metrics, calibration checks, interpretability diagnostics, confusion-matrix analysis, and risk-decile lift. The results illustrate the practical value of evaluating models from multiple angles. A model with strong ranking performance may still require calibration. A model with strong accuracy may still perform poorly on the fraud class. A model with high complexity may not outperform a simpler and more interpretable baseline.

The paper also emphasizes governance. In auditing, a machine-learning model is not merely a technical artifact. It is part of a professional assurance process. Data provenance, leakage prevention, validation, explanation, human review, documentation, and monitoring are therefore necessary conditions for responsible use. Without these safeguards, machine learning can create false confidence. With these safeguards, it can become a disciplined extension of audit risk assessment.

The included GitHub package makes the study reproducible and adaptable. Researchers can replace the synthetic dataset with approved real data, add additional models, incorporate SHAP explanations, run chronological validation, or extend the framework to transaction-level audit testing. Practitioners can use the package as a prototype for developing internal audit analytics tools with stronger documentation and model governance. The study therefore provides both a manuscript and a practical foundation for future empirical work on machine-learning-enhanced external auditing.


## Data and Code Availability


The reproducibility package accompanying this manuscript contains Python code for generating the synthetic demonstration dataset, fitting the machine-learning models, calculating all reported metrics, and reproducing all manuscript figures and tables. The included dataset is synthetic and generated entirely by the code. It does not contain client audit data, confidential firm data, or personally identifiable information. The analysis can be reproduced by installing the package requirements and running the main analysis script. If approved real data are later used, the public repository should either include an anonymized processed dataset or provide clear instructions for obtaining access from the corresponding author, subject to confidentiality and licensing restrictions.


## References


- Albrecht, W. S., Albrecht, C. O., Albrecht, C. C., & Zimbelman, M. F. (2018). Fraud examination (6th ed.). Cengage Learning.

- American Institute of Certified Public Accountants. (2020). AU-C Section 240: Consideration of fraud in a financial statement audit. AICPA Professional Standards.

- Appelbaum, D., Kogan, A., & Vasarhelyi, M. A. (2017). Big data and analytics in the modern audit engagement: Research needs. Auditing: A Journal of Practice & Theory, 36(4), 1-27.

- Association of Certified Fraud Examiners. (2024). Occupational Fraud 2024: A Report to the Nations. ACFE.

- Bell, T. B., & Carcello, J. V. (2000). A decision aid for assessing the likelihood of fraudulent financial reporting. Auditing: A Journal of Practice & Theory, 19(1), 169-184.

- Beneish, M. D. (1999). The detection of earnings manipulation. Financial Analysts Journal, 55(5), 24-36.

- Bolton, R. J., & Hand, D. J. (2002). Statistical fraud detection: A review. Statistical Science, 17(3), 235-255.

- Breiman, L. (2001). Random forests. Machine Learning, 45, 5-32.

- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly Weather Review, 78(1), 1-3.

- Brown-Liburd, H., Issa, H., & Lombardi, D. (2015). Behavioral implications of big data's impact on audit judgment and decision making and future research directions. Accounting Horizons, 29(2), 451-468.

- Cecchini, M., Aytug, H., Koehler, G. J., & Pathak, P. (2010). Detecting management fraud in public companies. Management Science, 56(7), 1146-1160.

- Chen, H., Chiang, R. H. L., & Storey, V. C. (2012). Business intelligence and analytics: From big data to big impact. MIS Quarterly, 36(4), 1165-1188.

- Committee of Sponsoring Organizations of the Treadway Commission. (2013). Internal Control-Integrated Framework. COSO.

- Committee of Sponsoring Organizations of the Treadway Commission. (2016). Fraud Risk Management Guide. COSO and ACFE.

- Dechow, P. M., Ge, W., Larson, C. R., & Sloan, R. G. (2011). Predicting material accounting misstatements. Contemporary Accounting Research, 28(1), 17-82.

- Earley, C. E. (2015). Data analytics in auditing: Opportunities and challenges. Business Horizons, 58(5), 493-500.

- Fanning, K. M., & Cogger, K. O. (1998). Neural network detection of management fraud using published financial data. International Journal of Intelligent Systems in Accounting, Finance & Management, 7(1), 21-41.

- Fawcett, T. (2006). An introduction to ROC analysis. Pattern Recognition Letters, 27(8), 861-874.

- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. The Annals of Statistics, 29(5), 1189-1232.

- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. Proceedings of the 34th International Conference on Machine Learning, 1321-1330.

- Hastie, T., Tibshirani, R., & Friedman, J. (2009). The elements of statistical learning: Data mining, inference, and prediction (2nd ed.). Springer.

- International Auditing and Assurance Standards Board. (2019). ISA 315 (Revised 2019): Identifying and assessing the risks of material misstatement. IAASB.

- International Auditing and Assurance Standards Board. (2025). ISA 240 (Revised): The auditor's responsibilities relating to fraud in an audit of financial statements. IAASB.

- Issa, H., Sun, T., & Vasarhelyi, M. A. (2016). Research ideas for artificial intelligence in auditing: The formalization of audit and workforce supplementation. Journal of Emerging Technologies in Accounting, 13(2), 1-20.

- James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). An introduction to statistical learning: With applications in Python. Springer.

- King, G., & Zeng, L. (2001). Logistic regression in rare events data. Political Analysis, 9(2), 137-163.

- Kirkos, E., Spathis, C., & Manolopoulos, Y. (2007). Data mining techniques for the detection of fraudulent financial statements. Expert Systems with Applications, 32(4), 995-1003.

- Kokina, J., & Davenport, T. H. (2017). The emergence of artificial intelligence: How automation is changing auditing. Journal of Emerging Technologies in Accounting, 14(1), 115-122.

- Kokina, J., & Blanchette, S. (2019). Early evidence of digital labor in accounting: Innovation with robotic process automation. International Journal of Accounting Information Systems, 35, 100431.

- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.

- Moffitt, K. C., Rozario, A. M., & Vasarhelyi, M. A. (2018). Robotic process automation for auditing. Journal of Emerging Technologies in Accounting, 15(1), 1-10.

- Moussa, M., Ratterman, C., Zhang, W., Zhe, S., & Sun, Y. (2026). DeepCut: adaptive neural network thresholds for precipitation phase partitioning. Machine Learning: Earth, 2(1), 015009. https://doi.org/10.1088/3049-4753/ae5066

- Ngai, E. W. T., Hu, Y., Wong, Y. H., Chen, Y., & Sun, X. (2011). The application of data mining techniques in financial fraud detection: A classification framework and an academic review of literature. Decision Support Systems, 50(3), 559-569.

- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. Proceedings of the 22nd International Conference on Machine Learning, 625-632.

- Perols, J. (2011). Financial statement fraud detection: An analysis of statistical and machine learning algorithms. Auditing: A Journal of Practice & Theory, 30(2), 19-50.

- Phua, C., Lee, V., Smith, K., & Gayler, R. (2010). A comprehensive survey of data mining-based fraud detection research. Artificial Intelligence Review, 14, 1-14.

- Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. Advances in Large Margin Classifiers, 10(3), 61-74.

- Public Company Accounting Oversight Board. (n.d.). AS 2110: Identifying and assessing risks of material misstatement. PCAOB Auditing Standards.

- Public Company Accounting Oversight Board. (n.d.). AS 2401: Consideration of fraud in a financial statement audit. PCAOB Auditing Standards.

- Public Company Accounting Oversight Board. (n.d.). AS 2301: The auditor's responses to the risks of material misstatement. PCAOB Auditing Standards.

- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). Why should I trust you? Explaining the predictions of any classifier. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 1135-1144.

- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLOS ONE, 10(3), e0118432.

- Sun, T., & Vasarhelyi, M. A. (2017). Deep learning and the future of auditing: How an evolving technology could transform analysis and improve judgment. The CPA Journal, 87(6), 24-29.

- Vasarhelyi, M. A., Kogan, A., & Tuttle, B. M. (2015). Big data in accounting: An overview. Accounting Horizons, 29(2), 381-396.

- West, J., & Bhattacharya, M. (2016). Intelligent financial fraud detection: A comprehensive review. Computers & Security, 57, 47-66.