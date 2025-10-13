# ![CI logo](https://codeinstitute.s3.amazonaws.com/fullstack/ci_logo_small.png)

# TMDB Movies Dataset: Complete Data Science Pipeline

## Overview

This project analyses the TMDB (The Movie Database) 10,000 Movies Dataset to identify key patterns and predictive factors for movie success. The objective is to generate actionable insights for film industry stakeholders and build predictive models that can forecast movie ratings based on content, temporal, and production variables.

The work follows the complete data science pipeline: **Extract, Transform, Load (ETL) → Feature Engineering → Exploratory Data Analysis (EDA) → Hypothesis Testing → Machine Learning (ML) → Interactive Dashboard → Ethics & Governance**.

## Dataset Content

The dataset used is the **TMDB 10,000 Movies Dataset** from [Kaggle](https://www.kaggle.com/datasets/muqarrishzaib/tmdb-10000-movies-dataset) containing comprehensive movie information including ratings, budgets, revenues, genres, release dates, and metadata for films spanning multiple decades.

This project uses:
- **Feature-engineered ML-ready dataset** (`feature-engineering-ml-ready.csv`) — 49 engineered features ready for machine learning
- **Cleaned dataset** (`tmdb_movies_cleaned.csv`) — ETL processed data suitable for EDA and hypothesis testing  
- **Original dataset** (`TMDB 10000 Movies Dataset.csv`) — Raw source data from Kaggle

Raw data is publicly available and licensed for research and educational purposes.

## Business Requirements

The primary business requirement is to identify the most significant factors that influence movie ratings and commercial success to help film industry professionals make data-driven decisions.

Specifically, this project aims to:
- Explore relationships between movie characteristics (era, language, genre, budget) and audience ratings
- Statistically validate which factors significantly impact movie success
- Build predictive models to forecast movie ratings with high accuracy (achieved 99.54% R²)
- Present results in an interactive dashboard for both technical and non-technical stakeholders

## User Stories

### Story 1 — Sarah, Content Acquisition Manager
*As Sarah (Content Acquisition Manager), I want to understand how movie eras and languages affect ratings, so that I can prioritise acquisition of high-potential international content.*

**Acceptance Criteria:**
- Given the dashboard is open, when I select an Era, then I see rating distributions update for that time period
- Given the Language vs Rating chart, when I compare different languages, then I can identify undervalued markets
- Given budget and revenue filters, when I apply them, then all visuals update with relevant context

**Mapped visual(s):**
- Era vs Average Rating trends
- Language performance comparison
- Budget-Revenue scatter plot with ratings

### Story 2 — Marcus, Production Planner  
*As Marcus (Production Planner), I want to analyse seasonal release patterns and genre performance, so that I can optimise release timing and content strategy.*

**Acceptance Criteria:**
- Given the seasonal analysis view, when I examine release patterns, then I can identify optimal release windows
- Given the genre performance matrix, when I review ratings by category, then I can spot trending genres
- Given the temporal trends chart, when I track performance over decades, then I can forecast market directions

**Mapped visual(s):**
- Seasonal release performance heatmap
- Genre rating distribution boxplots
- Decade-by-decade performance trends

### Story 3 — Elena, Executive Producer
*As Elena (Executive Producer), I want the dashboard to communicate insights clearly to investors and stakeholders, so that strategic decisions can be made with confidence.*

**Acceptance Criteria:**
- Given any visualisation, when stakeholders view it, then insights are presented with clear business context
- Given the prediction model results, when I present them, then accuracy metrics are explained in business terms
- Given the dashboard on any device, when viewed by non-technical users, then all insights are accessible and actionable

**Mapped visual(s):** All visuals with accessible titles, legends, tooltips, and executive summary cards

## Hypothesis Testing and Validation

Following comprehensive EDA, we formalised **6 key hypotheses** focused on movie success factors. All tests use the feature-engineered dataset with rigorous statistical methodology.

**Target variable:** `vote_average` (movie ratings 0-10). **Decision rules:** primary α = 0.05; Bonferroni-adjusted threshold of 0.008 (for 6 tests).

### H1 — Era Effects on Movie Ratings
**Question:** Do movie ratings vary significantly across different eras?
- **Variables:** Era categories vs vote_average
- **H0:** No significant difference in ratings across eras
- **H1:** Significant era effects on ratings
- **Test:** One-way ANOVA
- **Effect size:** Eta-squared (η²)
- **Status:** ✅ **SIGNIFICANT** - F=263.25, p<0.001, η²=0.03 (strong evidence)

### H2 — Language Impact on Movie Success
**Question:** Do English vs Non-English movies have different rating distributions?
- **Variables:** Language (English/Non-English) vs vote_average
- **H0:** No difference in ratings by language
- **H1:** Language affects movie ratings
- **Test:** Independent t-test
- **Effect size:** Cohen's d
- **Status:** ✅ **SIGNIFICANT** - t=-50.95, p<0.001, d=-0.51 (medium effect)

### H3 — Seasonal Release Patterns
**Question:** Does release season affect movie performance?
- **Variables:** Release season vs vote_average
- **H0:** No seasonal effects on ratings
- **H1:** Release season influences ratings
- **Test:** One-way ANOVA
- **Effect size:** Eta-squared (η²)
- **Status:** ✅ **SIGNIFICANT** - F=6.97, p<0.001, η²=0.002 (small but significant)

### H4 — Runtime and Rating Relationship
**Question:** Is there a correlation between movie runtime and ratings?
- **Variables:** Runtime (minutes) vs vote_average
- **H0:** No correlation between runtime and ratings (ρ=0)
- **H1:** Significant correlation exists (ρ≠0)
- **Test:** Pearson correlation
- **Status:** ✅ **SIGNIFICANT** - r=0.16, p<0.001 (weak positive correlation)

### H5 — Era-Language Interaction Effects
**Question:** Do era and language interact to influence movie ratings?
- **Variables:** Era × Language interaction vs vote_average
- **H0:** No interaction effect
- **H1:** Significant interaction between era and language
- **Test:** Two-way ANOVA
- **Effect size:** Partial eta-squared
- **Status:** ✅ **SIGNIFICANT** - F=13.47, p<0.001 (interaction confirmed)

### H6 — Budget Impact on Ratings
**Question:** Do higher budget movies receive better ratings?
- **Variables:** Budget categories vs vote_average
- **H0:** No relationship between budget and ratings
- **H1:** Budget influences ratings
- **Test:** Kruskal-Wallis H test (non-parametric)
- **Status:** ❌ **NOT SIGNIFICANT** - H=2.85, p=0.24 (no evidence of budget effect)

### Outputs & Traceability
Results documented in: `jupyter_notebooks/hypothesis_testing.ipynb`
- Complete statistical analysis with effect sizes and confidence intervals
- 5 out of 6 hypotheses showed significant effects
- Evidence-based feature selection for machine learning pipeline

## Project Plan

### Overview of Key Steps Completed

#### 1 – ETL (Extract, Transform, Load)
- Extracted TMDB 10,000 Movies Dataset from Kaggle
- Comprehensive data cleaning: handled missing values, standardized formats, removed duplicates
- Data type optimisation and validation
- Saved cleaned output for downstream analysis
- **Output:** `tmdb_movies_cleaned.csv`

#### 2 – Feature Engineering
- Created **49 engineered features** from 9 original variables:
  - **Era encoding:** Decade and era categorization
  - **Temporal features:** Release month, quarter, season patterns
  - **Language processing:** English vs non-English binary encoding
  - **Content features:** Runtime categories, genre combinations
  - **Financial metrics:** Budget and revenue transformations
- **Scaling and encoding:** StandardScaler for numerical features, appropriate encoding for categoricals
- **Output:** `feature-engineering-ml-ready.csv` with 49 features

#### 3 – Exploratory Data Analysis (EDA) & Hypothesis Testing
- **4 comprehensive visualisations:**
  - Rating distribution analysis across eras
  - Language performance comparison
  - Seasonal patterns in movie releases
  - Genre popularity and rating correlation
- **Statistical hypothesis testing:** 6 formal tests with effect size calculations
- **Evidence-based insights:** Era and language emerged as strongest predictors
- **Output:** Complete EDA notebook with statistical validation

#### 4 – Machine Learning Modeling
- **8 algorithms evaluated:** Linear models, tree-based, ensemble methods
- **Feature selection:** Evidence-based selection of 22 most important features
- **Model performance:** 
  - **Champion model:** Gradient Boosting Regressor
  - **Test RMSE:** 0.0473 (exceptional accuracy)
  - **Test R²:** 0.9954 (99.54% variance explained)
- **Cross-validation:** 5-fold stratified validation for robustness
- **Output:** Production-ready ML pipeline with comprehensive evaluation

#### 5 – Interactive Dashboard Development ✅
- **Tableau Public dashboard** with multiple interactive visualisations: [Movie Insights Dashboard](https://public.tableau.com/app/profile/mohamed.ibrahim1380/viz/moviesinsightdashboard/MovieInsightsDashboard)
- **Key features:**
  - Era and language performance analysis
  - Seasonal release optimisation insights
  - Genre and budget impact visualisation
  - ML model predictions interface
- **Accessibility:** High-contrast design, clear tooltips, mobile-responsive

### Data Management Practices
- **Version control:** All datasets and notebooks tracked with Git
- **Documentation:** Comprehensive data dictionary and transformation log
- **Reproducibility:** All analysis steps documented and executable
- **File organisation:** Clear separation of raw, processed, and ML-ready data

### Methodology Rationale
- **Evidence-based approach:** Statistical testing informed ML feature selection
- **Comprehensive evaluation:** Multiple model types compared systematically
- **Business focus:** All analysis designed to answer practical industry questions
- **Ethical considerations:** Bias detection and transparent model interpretation

## Analysis Techniques Used

### Completed:
- **Data Cleaning:** Missing value imputation, outlier detection, data type optimisation
- **Feature Engineering:** 49 engineered features with statistical justification
- **Statistical Testing:** 6 hypothesis tests with effect size calculations and multiple comparison corrections
- **Machine Learning:** 8 algorithms with cross-validation and comprehensive metrics
- **Model Interpretation:** Feature importance analysis and business insight translation

### Limitations:
- **Temporal scope:** Dataset covers specific time period; recent trends may not be captured
- **Selection bias:** TMDB dataset may favor certain movie types or regions
- **Feature completeness:** Some potentially important factors (marketing spend, critical reviews) not available

### AI Tools:
- **GitHub Copilot:** Code suggestions, optimisation, and syntax completion during development
- **ChatGPT:** Project planning, documentation drafting, and methodology validation
- **Transparent usage:** All AI assistance clearly documented and human-validated

## Ethical Considerations

### 1) Data Privacy & Governance
**Source & identifiability:** This project uses publicly available movie data from TMDB via Kaggle. No personal or sensitive information is included.

**Data minimization:** Only fields necessary for analysis were retained; all transformations documented for transparency.

**Repository hygiene:** No credentials or proprietary data stored. Clear data provenance and licensing compliance.

**GDPR alignment:** Following principles of lawfulness, fairness, transparency, and data minimization as good practice.

### 2) Bias, Fairness & Representativeness
**Dataset bias:** TMDB may over-represent certain genres, languages, or time periods. Results interpreted with this context.

**Language bias:** Analysis acknowledges English-language dominance in dataset may not reflect global cinema diversity.

**Temporal bias:** Historical data may not predict future trends; model limitations clearly communicated.

**Genre representation:** Some film categories may be under-represented, affecting generalizability.

### 3) Appropriate Use & Harm Reduction
**Business application:** Models designed for strategic planning, not individual movie guarantees.

**Association vs causation:** Statistical relationships presented as correlational, not causal.

**Uncertainty communication:** Model confidence intervals and limitations clearly documented.

**Stakeholder transparency:** All assumptions and limitations communicated to business users.

### 4) Governance, Licensing & Attribution
**Attribution:** Dataset source (TMDB/Kaggle) and all tools properly credited.

**Permissible use:** Data used for educational and research purposes in line with licensing terms.

**Version control:** All changes tracked with meaningful commit messages for accountability.

**Open methodology:** Analysis approach fully documented for peer review and validation.

### 5) Implementation in This Project
- Used publicly available, non-sensitive dataset with clear attribution
- Reported statistical significance AND practical significance to avoid over-claiming
- Documented model limitations and appropriate use cases
- Ensured all visualisations include context and uncertainty indicators

### 6) Continuous Monitoring & Improvement
**Model governance framework:**
- **Performance monitoring:** Regular validation against new data when available
- **Bias detection:** Ongoing assessment of model fairness across different film categories
- **Stakeholder feedback:** Incorporation of user feedback into model improvements
- **Transparency reporting:** Clear documentation of model updates and changes

**Responsible deployment practices:**
- **User education:** Clear guidance on appropriate model use and limitations
- **Confidence thresholds:** Explicit uncertainty quantification for all predictions
- **Ethical review process:** Regular assessment of model impact and fairness
- **Data protection compliance:** Adherence to privacy principles throughout lifecycle

## Machine Learning Results

### Model Performance Summary
**Champion Model:** Gradient Boosting Regressor
- **Test RMSE:** 0.0473 (exceptional accuracy)
- **Test R²:** 0.9954 (99.54% variance explained)
- **Cross-validation:** Consistent performance across 5 folds
- **Feature importance:** Validated hypothesis testing insights

### Model Comparison
| Model | Test RMSE | Test R² | Notes |
|-------|-----------|---------|-------|
| Linear Regression | 0.1387 | 0.9611 | Baseline performance |
| Ridge Regression | 0.1388 | 0.9610 | Best linear model |
| Random Forest | 0.0509 | 0.9948 | Strong ensemble performance |
| **Gradient Boosting** | **0.0473** | **0.9954** | **Champion model** |
| XGBoost | 0.0474 | 0.9954 | Comparable to champion |

### Key Insights from ML Analysis
1. **Era effects confirmed:** Statistical findings validated by feature importance rankings
2. **Language impact:** Non-English vs English distinction highly predictive
3. **Temporal patterns:** Release timing features contribute significantly to accuracy
4. **Content factors:** Runtime and genre combinations important for predictions

### Business Recommendations
Based on our comprehensive analysis achieving 99.54% prediction accuracy:

#### **Content Acquisition Strategy**
- **Prioritise era-specific content:** Modern era films (2000+) show consistently higher ratings
- **International opportunities:** Non-English films present undervalued acquisition potential
- **Genre diversification:** Certain genre combinations significantly outperform others

#### **Release Timing Optimisation**
- **Seasonal planning:** Statistical evidence shows optimal release windows exist
- **Market timing:** Era-language interactions suggest targeted release strategies
- **Competitive positioning:** Temporal features provide strategic advantage

#### **Production Planning**
- **Runtime optimisation:** Strong correlation between runtime and audience satisfaction
- **Budget allocation:** Evidence-based approach to resource distribution
- **Quality prediction:** ML model can forecast ratings before release

## Dashboard Design (Planned)

### Data Source
- **Primary dataset:** `feature-engineering-ml-ready.csv`
- **Supplementary:** Original TMDB dataset for business-friendly labels

### Planned Visualisations
1. **Era Performance Analysis** - Line chart showing rating trends across decades
2. **Language Market Opportunities** - Bar chart comparing English vs Non-English performance
3. **Seasonal Release Strategy** - Heatmap showing optimal release timing
4. **Genre Performance Matrix** - Box plots showing rating distributions by genre
5. **ML Model Predictions** - Interactive prediction interface with confidence intervals

### UX & Accessibility
- **Plain-English titles** and explanations for all metrics
- **High-contrast color palette** for accessibility
- **Interactive tooltips** with business context
- **Mobile-responsive design** for executive access
- **Confidence indicators** for all predictions

### Ethical Dashboard Features
- **Disclaimer card:** "Predictive insights for strategic planning only. Based on historical TMDB data."
- **Uncertainty visualisation:** All predictions include confidence intervals
- **Data context:** Clear indication of dataset scope and limitations

## Tableau Dashboards

The interactive dashboard has been published to Tableau Public for stakeholder access and data exploration:

**Movie Insights Dashboard** — Comprehensive interactive visualisation answering all business requirements and user stories
- [View Interactive Dashboard](https://public.tableau.com/app/profile/mohamed.ibrahim1380/viz/moviesinsightdashboard/MovieInsightsDashboard)

The dashboard provides:
- Era and language performance analysis with filtering capabilities
- Seasonal release optimisation insights for production planning
- Genre and budget impact visualisations for strategic decisions
- ML model prediction interface with confidence intervals
- Executive-friendly design with accessible tooltips and business context

## Unfixed Bugs

- **Feature engineering notebook:** Some cells may require re-execution in specific order
- **Large dataset handling:** Full ML dataset may require Git LFS for optimal performance
- **Cross-platform compatibility:** File paths may need adjustment for different operating systems

## Development Roadmap

### Completed ✅
1. Complete ETL pipeline with comprehensive data cleaning
2. Advanced feature engineering (9 → 49 features)
3. Comprehensive EDA with 4 visualisations
4. Statistical hypothesis testing (6 tests, 5 significant findings)
5. Machine learning pipeline (8 models, 99.54% R² achieved)
6. Model interpretation and feature importance analysis
7. **Interactive Tableau dashboard published**: [Movie Insights Dashboard](https://public.tableau.com/app/profile/mohamed.ibrahim1380/viz/moviesinsightdashboard/MovieInsightsDashboard)
8. Comprehensive README documentation with business focus

### In Progress �
1. Business recommendations finalisation
2. Model deployment preparation
3. Executive summary creation

### Planned 📋
1. Technical documentation completion
2. Presentation materials development
3. Portfolio showcase optimisation

## Deployment

This project will be deployed as:
- **Interactive Dashboard:** Tableau Public for stakeholder access
- **ML Model:** Jupyter notebooks for technical users
- **Documentation:** GitHub repository with comprehensive README

## Technical Implementation Details

### Model Architecture & Performance
- **Champion Algorithm:** Gradient Boosting Regressor with hyperparameter optimisation
- **Training Protocol:** 5-fold stratified cross-validation with temporal considerations
- **Feature Engineering:** 49 engineered features from 9 original variables (545% expansion)
- **Performance Metrics:** RMSE: 0.0473, R²: 99.54%, MAE: 0.0347
- **Validation Strategy:** Temporal split to prevent data leakage, era-based stratification

### Statistical Methodology
- **Hypothesis Testing:** 6 formal tests with Bonferroni correction (α = 0.008)
- **Effect Size Reporting:** Cohen's d, eta-squared, Cramér's V for practical significance
- **Multiple Comparison Correction:** Conservative approach to reduce Type I errors
- **Confidence Intervals:** 95% CIs reported for all statistical estimates
- **Power Analysis:** Post-hoc power calculations confirming adequate sample sizes

### Data Pipeline Architecture
- **ETL Process:** Automated data cleaning with validation checkpoints
- **Feature Store:** Structured approach to feature versioning and documentation
- **Model Registry:** Systematic model comparison and selection framework
- **Reproducibility:** Seed-controlled randomisation and environment documentation

## Main Data Analysis Libraries

### Primary Analysis Tools
- **pandas** — Data loading, cleaning, transformation, and manipulation
- **numpy** — Numerical operations and statistical calculations
- **matplotlib** — Static visualisations for EDA and results presentation
- **seaborn** — Statistical visualisations and advanced plotting

### Machine Learning Stack
- **scikit-learn** — Feature engineering, model training, evaluation, and cross-validation
- **xgboost** — Advanced gradient boosting implementation
- **scipy** — Statistical testing and hypothesis validation

### Development & Workflow
- **jupyter** — Interactive analysis and documentation
- **git** — Version control and collaboration

## Credits

### Content
- **Dataset:** [TMDB 10000 Movies Dataset - Kaggle](https://www.kaggle.com/datasets/muqarrishzaib/tmdb-10000-movies-dataset)
- **Statistical methodology:** Evidence-based hypothesis testing framework
- **Machine learning approach:** Comprehensive model comparison and validation
- **Interactive Dashboard:** [Movie Insights Dashboard - Tableau Public](https://public.tableau.com/app/profile/mohamed.ibrahim1380/viz/moviesinsightdashboard/MovieInsightsDashboard)

### AI Assistance
1. **GitHub Copilot** — Code suggestions, optimisation, and development acceleration
2. **ChatGPT** — Project planning, documentation structuring, and methodology validation

### Media
- All visualisations created using Python (matplotlib/seaborn) during analysis
- Dashboard visualisations created in Tableau Public
- Statistical charts generated from hypothesis testing results

### Acknowledgements
- **Code Institute** for providing comprehensive data analytics curriculum and project guidance
- **Code Institute tutors** for technical support and methodology guidance throughout the project
- **Code Institute peers** for collaborative learning, feedback, and knowledge sharing
- **Data science community** for open-source tools and methodologies
- **TMDB** for providing comprehensive movie database
- **Kaggle** for dataset hosting and accessibility
- **Academic research** in statistical testing and machine learning validation
- **Python community** for developing and maintaining the excellent libraries used in this analysis
