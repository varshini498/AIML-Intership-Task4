## Binary Classification using Logistic Regression:

This project provides a comprehensive demonstration of Binary Classification using Logistic Regression on the Breast Cancer Wisconsin dataset. The workflow is structured across data preparation, model fitting, and performance evaluation.

1. Data Preprocessing
Data preparation is crucial for model success. The dataset was first partitioned using a Train/Test Split (70% for training, 30% for testing) to ensure the model's performance could be accurately measured on unseen data. Crucially, Feature Standardization was applied using StandardScaler. This transforms the features so they have a mean of 0 and a standard deviation of 1, preventing features with larger initial scales from disproportionately influencing the model's weights.

2. Model and Evaluation
A Logistic Regression model, which is fundamentally a linear classifier, was fitted to the preprocessed training data. The model's key component is the Sigmoid Function (σ(z)=1/(1+e−z
 )). This function converts the model's raw linear output into a probability p between 0 and 1, enabling the binary classification decision. Evaluation utilized several metrics: the Confusion Matrix to break down prediction errors, and aggregate scores like Precision, Recall, and ROC-AUC to quantify performance.

3. Threshold Tuning
The evaluation recognized the medical nature of the problem, where minimizing False Negatives (missed cancers) is paramount. Therefore, Recall was established as the primary metric for prioritization. The default classification threshold of 0.5 was deliberately lowered (e.g., to 0.3). This action forces the model to classify more ambiguous cases as positive, thereby increasing Recall (fewer False Negatives) but resulting in a trade-off: a likely decrease in Precision (more False Positives/false alarms). This demonstrates a practical scenario of tuning the model to meet specific operational requirements.