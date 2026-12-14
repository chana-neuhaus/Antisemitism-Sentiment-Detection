
Overview 

	This project utilized NLP and Supervised Machine Learning to build a binary classification model that classifies social media texts as antisemitic vs. non-antisemitic.  

Introduction
Antisemitism has existed throughout history and continues to adapt to new forms of communication. In the digital age, social media has become a major platform for the spread of antisemitic content due to its wide reach, anonymity, and rapid information sharing.

Recent events, including the October 7 attacks and subsequent conflicts in the Middle East, have heightened concerns about antisemitic incidents worldwide. Because many of these trends are reflected on social media, monitoring online discourse can help Jewish organizations identify emerging threats and respond proactively to protect their communities.


Objective:
This project uses foundational NLP and machine learning to build a model that classifies social media text as antisemitic or non-antisemitic. This model represents an initial step toward addressing antisemitism on social media by enabling the detection of potentially harmful content.

Definitions: 
This project utilizes the working definition of antisemitism presented by the International Holocaust Remembrance Alliance (henceforth, IHRA). This definition is widely adopted and commonly used in contemporary discussions of antisemitism. (It should be noted that, as this is a supervised learning project, where the model learns directly from data, the IHRA definition is not directly influencing class predictions and probabilities. Rather, the annotations in the dataset reflect the IHRA definition, and this is the definition we will use in the evaluation of our model.)   According to the IHRA:
“Antisemitism is a certain perception of Jews, which may be expressed as hatred toward Jews. Rhetorical and physical manifestations of antisemitism are directed toward Jewish or non-Jewish individuals and/or their property, toward Jewish community institutions and religious facilities. (International Holocaust Remembrance Alliance, 2016)
The IHRA documentation goes on to provide examples, including calling for violence against Jews, accusing Jews of wrongdoing committed by a single person or group, Holocaust denial, using antisemitic tropes or stereotypes, and denying the State of Israel’s right to exist. 

In its documentation, the IHRA makes clear that classifying antisemitic speech is a complex and nuanced matter. For example, while the IHRA classifies speech that questions or denies the State of Israel’s right to exist, it stipulates that criticism of the State of Israel of the kind that might be leveled at any legitimate government is legitimate free speech. 
	
	While the IHRA definition is widely accepted and supported, it has not been universally adopted. Notably, in a controversial move, the mayor of New York City chose to explicitly remove this definition from the city's legislation. While this author would argue for the importance of a clearly delineated definition, many find such definitions too harsh or restrictive of legitimate free speech. This raises the challenge of value alignment (aligning ML models with human values), specifically when dealing with normative ambiguity (uncertainty or debate about norms and values). Essentially, an ethical issue that has yet to be resolved by human experts is being transferred to a Machine Learning model. Even if the model were to perform with near-perfect accuracy (an unrealistic goal, as we will further explore), some would argue with the results. It is important to keep this in mind when evaluating this model's results.  
Challenges: 
	Aside from the ethical ambiguity underlying the domain, there are additional complexities that make this task uniquely challenging. Firstly, there is the ever-evolving nature of antisemitic trends in lexicon and thought. The tropes and stereotypes in use today on social media are not the same as those of twenty or even ten years ago. While the dataset was updated three years ago, there are already many phrases that are obviously antisemitic in today’s environment, but would not be recognized by the model. Additionally, whether a given sentence is anti-Semitic largely depends on context. The documentation of the ISCA dataset provides an interesting example: most occurrences of a certain derogatory term appear in a pro-Jewish context, condemning its use. Another example would be sentences that sound entirely harmless when taken out of context (for instance, Nick Fuentes’ infamous statements about the unfathomability of 6 million cookies)
Then there is the more technical problem of suboptimal data. The ISCA dataset, which, to begin with, is not particularly large, suffers from extreme class imbalance. Only 17% of the approximately 11,000 tweets are labeled “biased” (antisemitic). Training a model to achieve high recall for the positive class while maintaining decent precision is, therefore, extremely challenging. 

Methodology
	While many approaches and routes have been explored for this problem, I chose one that aligns with my interests as a data science student exploring the applications of Natural Language Processing. The text was minimally preprocessed and then encoded with BERT embeddings. I chose Logistic Regression to train the model because of its performance, efficiency, and ability to provide class-probability estimates. I experimented with resampling options and class probability thresholds, but ultimately the default settings produced the best performance. After training the final model, I deployed the model as a basic app on Streamlit. The app can be viewed here.
Results: 
 
As seen in the Classification report, the model is strongest at correctly identifying non-antisemitic posts, whereas recall is slightly lower on antisemitic posts, and precision is significantly low. When testing the model on entirely new samples, I experienced similar results. The model rarely mislabeled non-antisemitic posts, but it struggled to identify antisemitic posts. Obviously, the more ambiguous the statement, the more the model struggled. 

Recommendation: 
	The model's unreliable performance makes it unlikely to serve as a standalone solution for monitoring antisemitism. Used in conjunction with other measures, however, it can be an important part of a technology stack. For example, research has shown that Large Language Models perform well at detecting antisemitism. These models are very expensive, however, and therefore an inefficient solution at scale. An organization looking to monitor antisemitism on social media might use this model to flag posts, then have an LLM (or a human expert) review posts labeled as antisemitic.  
	In the future, I hope to continue exploring ways to develop this model further. Possible improvements might include fine-tuning BERT embeddings or using a more advanced Deep Learning method to train the model. 

	
