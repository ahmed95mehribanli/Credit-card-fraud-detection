Credit Card Fraud Detection

1.	Introduction:

•	Credit card fraud is a growing problem in the financial industry, with billions of dollars lost each year due to fraudulent activities. As more transactions are conducted online, the risk of fraud continues to increase. Detecting and preventing credit card fraud is a critical challenge for financial institutions and requires the use of advanced data analytics techniques.

•	Background: 
Credit card fraud is a complex problem that requires the use of sophisticated data science techniques to identify and prevent fraudulent transactions. Traditional methods of fraud detection, such as manual monitoring and rule-based systems, are not sufficient in today's digital age. Machine learning algorithms and predictive modeling techniques have proven to be effective in detecting fraudulent activities and are widely used in the financial industry.

•	Purpose: 
The purpose of this case study is to develop a predictive model for credit card fraud detection using machine learning algorithms. By building a robust and accurate model, we can help financial institutions identify fraudulent transactions in real-time, reducing the financial losses associated with credit card fraud.

•	Research Questions: 
The primary research questions for this case study are:
o	What features in the credit card transaction data are most important in predicting fraudulent transactions?
o	Which machine learning algorithms and feature selection techniques are most effective for credit card fraud detection?
o	How can we optimize the model to minimize false positives while maximizing the detection of fraudulent transactions?

•	Significance: 
The significance of this case study lies in its potential to help financial institutions reduce the risk of financial losses due to credit card fraud. By developing a reliable and accurate model, financial institutions can identify fraudulent transactions in real-time, prevent losses, and improve customer trust. Additionally, this study contributes to the field of data science by exploring the effectiveness of various machine learning algorithms and feature selection techniques for credit card fraud detection.






2.	Business Problem:

•	Credit card fraud is a major concern for financial institutions and their customers. The purpose of this case study is to develop a predictive model that can identify fraudulent transactions in real-time and prevent financial losses for both the institutions and their customers.
•	By analyzing historical transaction data and identifying patterns and trends, the goal is to build an accurate and robust predictive model that can detect fraudulent transactions with a high level of accuracy and minimal false positives.
•	The successful completion of this project can provide financial institutions with an effective tool to combat credit card fraud, protect their customers' assets, and maintain their reputation. It can also help to minimize the cost associated with investigating and resolving fraudulent transactions.


3.	Data Description:

•	Data Source: 
The data used in this case study was obtained from Kaggle's "Credit Card Fraud Detection" competition (https://www.kaggle.com/datasets/mishra5001/credit-card?select=application_data.csv). It consists of 2 datasets:
o	“application_data.csv” - This dataset contains information about loan applicants, including their demographics, financial history, and credit bureau data. It has 307,511 rows and 122 columns.
o	“previous_application.csv” - This dataset contains information about previous loan applications made by the same applicants in the application_data.csv dataset. It has 1,670,214 rows and 37 columns.

•	Data Characteristics: 
o	The “application_data.csv” dataset has 307,511 rows and 122 columns. Each row represents a unique loan application, and each column represents a specific attribute of the application. The dataset contains a mix of categorical and numerical data, as well as some missing values.
o	The “previous_application.csv” dataset has 1,670,214 rows and 37 columns. Each row represents a unique previous loan application made by the same applicant in the application_data.csv dataset, and each column represents a specific attribute of the application. This dataset also contains a mix of categorical and numerical data, as well as some missing values.




•	Data Dictionary: 

The datasets include the following variables:

“application_data.csv”
o	"SK_ID_CURR": ID of loan in our sample (numeric)                  
o	"TARGET": (1 - client with payment difficulties: he/she had late payment more than X days on at least one of the first Y installments of the loan in our sample, 0 - all other cases)                      
o	"NAME_CONTRACT_TYPE": Identification if loan is cash or revolving (categorical)          
o	"CODE_GENDER": Identification if loan is cash or revolving (categorical)                 
o	"FLAG_OWN_CAR": Flag if the client owns a car (categorical)                
o	"FLAG_OWN_REALTY": Flag if client owns a house or flat (categorical)             
o	"CNT_CHILDREN": Number of children the client has (numeric)                
o	"AMT_INCOME_TOTAL": Income of the client (numeric)            
o	"AMT_CREDIT": Credit amount of the loan (numeric)                  
o	"AMT_ANNUITY": Loan annuity (numeric)                 
o	"AMT_GOODS_PRICE": For consumer loans it is the price of the goods for which the loan is given (numeric)             
o	"NAME_TYPE_SUITE": Who was accompanying client when he was applying for the loan (categorical)             
o	"NAME_INCOME_TYPE": Clients income type (categorical)            
o	"NAME_EDUCATION_TYPE": Clients income type (categorical)         
o	"NAME_FAMILY_STATUS": Family status of the client (categorical)          
o	"NAME_HOUSING_TYPE": What is the housing situation of the client (categorical)           
o	"REGION_POPULATION_RELATIVE": Normalized population of region where client lives (numeric)  
o	"DAYS_BIRTH": Client's age in days at the time of application (numeric)                  
o	"DAYS_EMPLOYED": How many days before the application the person started current employment (numeric)               
o	"DAYS_REGISTRATION": How many days before the application did client change his registration (numeric)           
o	"DAYS_ID_PUBLISH": How many days before the application did client change the identity document with which he applied for the loan (numeric)             
o	"OWN_CAR_AGE": Age of client's car (numeric)                 
o	"FLAG_MOBIL": Did client provide mobile phone (1=Yes, 0=No)                  
o	"FLAG_EMP_PHONE": Did client provide work phone (1=Yes, 0=No)              
o	"FLAG_WORK_PHONE": Did client provide home phone (1=Yes, 0=No)            
o	"FLAG_CONT_MOBILE": Was mobile phone reachable (1=Yes, 0=No)           
o	"FLAG_PHONE": Did client provide home phone (1=Yes, 0=No)                  
o	"FLAG_EMAIL": Did client provide email (1=Yes, 0=No)                  
o	"OCCUPATION_TYPE": What kind of occupation does the client have             
o	"CNT_FAM_MEMBERS": How many family members does client have (numeric)             
o	"REGION_RATING_CLIENT": Our rating of the region where client lives (numeric)        
o	"REGION_RATING_CLIENT_W_CITY": Our rating of the region where client lives with taking city into account (numeric) 
o	"WEEKDAY_APPR_PROCESS_START": On which day of the week did the client apply for the loan (categorical)  
o	"HOUR_APPR_PROCESS_START": Approximately at what hour did the client apply for the loan (numeric)     
o	"REG_REGION_NOT_LIVE_REGION": Flag if client's permanent address does not match contact address (1=different, 0=same)  
o	"REG_REGION_NOT_WORK_REGION": Flag if client's permanent address does not match work address (1=different, 0=same) 
o	"LIVE_REGION_NOT_WORK_REGION": Flag if client's contact address does not match work address (1=different, 0=same) 
o	"REG_CITY_NOT_LIVE_CITY": Flag if client's permanent address does not match contact address (1=different, 0=same)      
o	"REG_CITY_NOT_WORK_CITY": Flag if client's permanent address does not match work address (1=different, 0=same)      
o	"LIVE_CITY_NOT_WORK_CITY": Flag if client's contact address does not match work address (1=different, 0=same)     
o	"ORGANIZATION_TYPE": Type of organization where client works (categorical)           
o	"EXT_SOURCE_1": Normalized score from external data source (numeric)                
o	"EXT_SOURCE_2": Normalized score from external data source (numeric)                
o	"EXT_SOURCE_3": Normalized score from external data source (numeric)                
o	"APARTMENTS_AVG": Normalized information about building where the client lives (numeric)              
o	"BASEMENTAREA_AVG": Normalized information about building where the client lives (numeric)            
o	"YEARS_BEGINEXPLUATATION_AVG": Normalized information about building where the client lives (numeric) 
o	"YEARS_BUILD_AVG": Normalized information about building where the client lives (numeric)             
o	"COMMONAREA_AVG": Normalized information about building where the client lives (numeric)              
o	"ELEVATORS_AVG": Normalized information about building where the client lives (numeric)               
o	"ENTRANCES_AVG": Normalized information about building where the client lives (numeric)               
o	"FLOORSMAX_AVG": Normalized information about building where the client lives (numeric)               
o	"FLOORSMIN_AVG": Normalized information about building where the client lives (numeric)               
o	"LANDAREA_AVG": Normalized information about building where the client lives (numeric)                
o	"LIVINGAPARTMENTS_AVG": Normalized information about building where the client lives (numeric)        
o	"LIVINGAREA_AVG": Normalized information about building where the client lives (numeric)              
o	"NONLIVINGAPARTMENTS_AVG": Normalized information about building where the client lives (numeric)     
o	"NONLIVINGAREA_AVG": Normalized information about building where the client lives (numeric)           
o	"APARTMENTS_MODE": Normalized information about building where the client lives (numeric)             
o	"BASEMENTAREA_MODE": Normalized information about building where the client lives (numeric)           
o	"YEARS_BEGINEXPLUATATION_MODE": Normalized information about building where the client lives (numeric)
o	"YEARS_BUILD_MODE": Normalized information about building where the client lives (numeric)            
o	"COMMONAREA_MODE": Normalized information about building where the client lives (numeric)             
o	"ELEVATORS_MODE": Normalized information about building where the client lives (numeric)              
o	"ENTRANCES_MODE": Normalized information about building where the client lives (numeric)              
o	"FLOORSMAX_MODE": Normalized information about building where the client lives (numeric)              
o	"FLOORSMIN_MODE": Normalized information about building where the client lives (numeric)              
o	"LANDAREA_MODE": Normalized information about building where the client lives (numeric)               
o	"LIVINGAPARTMENTS_MODE": Normalized information about building where the client lives (numeric)       
o	"LIVINGAREA_MODE": Normalized information about building where the client lives (numeric)             
o	"NONLIVINGAPARTMENTS_MODE": Normalized information about building where the client lives (numeric)    
o	"NONLIVINGAREA_MODE": Normalized information about building where the client lives (numeric)          
o	"APARTMENTS_MEDI": Normalized information about building where the client lives (numeric)             
o	"BASEMENTAREA_MEDI": Normalized information about building where the client lives (numeric)           
o	"YEARS_BEGINEXPLUATATION_MEDI": Normalized information about building where the client lives (numeric)
o	"YEARS_BUILD_MEDI": Normalized information about building where the client lives (numeric)            
o	"COMMONAREA_MEDI": Normalized information about building where the client lives (numeric)             
o	"ELEVATORS_MEDI": Normalized information about building where the client lives (numeric)              
o	"ENTRANCES_MEDI": Normalized information about building where the client lives (numeric)              
o	"FLOORSMAX_MEDI": Normalized information about building where the client lives (numeric)              
o	"FLOORSMIN_MEDI": Normalized information about building where the client lives (numeric)              
o	"LANDAREA_MEDI": Normalized information about building where the client lives (numeric)               
o	"LIVINGAPARTMENTS_MEDI": Normalized information about building where the client lives (numeric)       
o	"LIVINGAREA_MEDI": Normalized information about building where the client lives (numeric)             
o	"NONLIVINGAPARTMENTS_MEDI": Normalized information about building where the client lives (numeric)    
o	"NONLIVINGAREA_MEDI": Normalized information about building where the client lives (numeric)          
o	"FONDKAPREMONT_MODE": Normalized information about building where the client lives (categorical)          
o	"HOUSETYPE_MODE": Normalized information about building where the client lives (categorical)              
o	"TOTALAREA_MODE": Normalized information about building where the client lives (numeric)              
o	"WALLSMATERIAL_MODE": Normalized information about building where the client lives (categorical)          
o	"EMERGENCYSTATE_MODE": Normalized information about building where the client lives (categorical)         
o	"OBS_30_CNT_SOCIAL_CIRCLE": How many observation of client's social surroundings with observable 30 DPD (days past due) default (numeric)    
o	"DEF_30_CNT_SOCIAL_CIRCLE": How many observation of client's social surroundings defaulted on 30 DPD (days past due) (numeric)    
o	"OBS_60_CNT_SOCIAL_CIRCLE": How many observation of client's social surroundings with observable 60 DPD (days past due) default (numeric)    
o	"DEF_60_CNT_SOCIAL_CIRCLE": How many observation of client's social surroundings defaulted on 60 (days past due) DPD (numeric)    
o	"DAYS_LAST_PHONE_CHANGE": How many days before application did client change phone (numeric)      
o	"FLAG_DOCUMENT_2": Did client provide document 2 (numeric)             
o	"FLAG_DOCUMENT_3": Did client provide document 3 (numeric)             
o	"FLAG_DOCUMENT_4": Did client provide document 4 (numeric)             
o	"FLAG_DOCUMENT_5": Did client provide document 5 (numeric)             
o	"FLAG_DOCUMENT_6": Did client provide document 6 (numeric)             
o	"FLAG_DOCUMENT_7": Did client provide document 7 (numeric)             
o	"FLAG_DOCUMENT_8": Did client provide document 8 (numeric)             
o	"FLAG_DOCUMENT_9": Did client provide document 9 (numeric)             
o	"FLAG_DOCUMENT_10": Did client provide document 10 (numeric)            
o	"FLAG_DOCUMENT_11": Did client provide document 11 (numeric)            
o	"FLAG_DOCUMENT_12": Did client provide document 12 (numeric)            
o	"FLAG_DOCUMENT_13": Did client provide document 13 (numeric)            
o	"FLAG_DOCUMENT_14": Did client provide document 14 (numeric)            
o	"FLAG_DOCUMENT_15": Did client provide document 15 (numeric)            
o	"FLAG_DOCUMENT_16": Did client provide document 16 (numeric)            
o	"FLAG_DOCUMENT_17": Did client provide document 17 (numeric)            
o	"FLAG_DOCUMENT_18": Did client provide document 18 (numeric)            
o	"FLAG_DOCUMENT_19": Did client provide document 19 (numeric)            
o	"FLAG_DOCUMENT_20": Did client provide document 20 (numeric)            
o	"FLAG_DOCUMENT_21": Did client provide document 21 (numeric)            
o	"AMT_REQ_CREDIT_BUREAU_HOUR": Number of enquiries to Credit Bureau about the client one hour before application (numeric)  
o	"AMT_REQ_CREDIT_BUREAU_DAY": Number of enquiries to Credit Bureau about the client one day before application (excluding one hour before application) (numeric)   
o	"AMT_REQ_CREDIT_BUREAU_WEEK": Number of enquiries to Credit Bureau about the client one week before application (excluding one day before application) (numeric)  
o	"AMT_REQ_CREDIT_BUREAU_MON": Number of enquiries to Credit Bureau about the client one month before application (excluding one week before application) (numeric)   
o	"AMT_REQ_CREDIT_BUREAU_QRT": Number of enquiries to Credit Bureau about the client 3 month before application (excluding one month before application) (numeric)   
o	"AMT_REQ_CREDIT_BUREAU_YEAR": Number of enquiries to Credit Bureau about the client one day year (excluding last 3 months before application) (numeric)

“previous_application.csv”
o	"SK_ID_PREV": ID of previous credit in Home credit related to loan in our sample (numeric)                 
o	"SK_ID_CURR": ID of loan in our sample (numeric)                 
o	"NAME_CONTRACT_TYPE": Contract product type of the previous application (categorical)         
o	"AMT_ANNUITY": Annuity of previous application (numeric)                
o	"AMT_APPLICATION": For how much credit did client ask on the previous application (numeric)            
o	"AMT_CREDIT": Final credit amount on the previous application. This differs from AMT_APPLICATION in a way that the AMT_APPLICATION is the amount for which the client initially applied for, but during our approval process he could have received different amount - AMT_CREDIT (numeric)                 
o	"AMT_DOWN_PAYMENT": Down payment on the previous application (numeric)           
o	"AMT_GOODS_PRICE": Goods price of good that client asked for (if applicable) on the previous application (numeric)            
o	"WEEKDAY_APPR_PROCESS_START": On which day of the week did the client apply for previous application (categorical) 
o	"HOUR_APPR_PROCESS_START": Approximately at what day hour did the client apply for the previous application (numeric)    
o	"FLAG_LAST_APPL_PER_CONTRACT": Flag if it was last application for the previous contract. Sometimes by mistake of client or our clerk there could be more applications for one single contract (categorical)
o	"NFLAG_LAST_APPL_IN_DAY": Flag if the application was the last application per day of the client. Sometimes clients apply for more applications a day. Rarely it could also be error in our system that one application is in the database twice (numeric)     
o	“NFLAG_MICRO_CASH”: Flag Micro finance loan (numeric)
o	"RATE_DOWN_PAYMENT": Down payment rate normalized on previous credit (numeric)          
o	"RATE_INTEREST_PRIMARY": Interest rate normalized on previous credit (numeric)      
o	"RATE_INTEREST_PRIVILEGED": Interest rate normalized on previous credit (numeric)   
o	"NAME_CASH_LOAN_PURPOSE": Purpose of the cash loan (categorical)     
o	"NAME_CONTRACT_STATUS": Contract status of previous application (categorical)       
o	"DAYS_DECISION": Relative to current application when was the decision about previous application made (numeric)              
o	"NAME_PAYMENT_TYPE": Payment method that client chose to pay for the previous application (categorical)          
o	"CODE_REJECT_REASON": Why was the previous application rejected (categorical)         
o	"NAME_TYPE_SUITE": Who accompanied client when applying for the previous application (categorical)            
o	"NAME_CLIENT_TYPE": Was the client old or new client when applying for the previous application (categorical)           
o	"NAME_GOODS_CATEGORY": What kind of goods did the client apply for in the previous application (categorical)        
o	"NAME_PORTFOLIO": Was the previous application for CASH, POS, CAR (categorical)             
o	"NAME_PRODUCT_TYPE": Was the previous application x-sell o walk-in (categorical)          
o	"CHANNEL_TYPE": Through which channel we acquired the client on the previous application (categorical)               
o	"SELLERPLACE_AREA": Selling area of seller place of the previous application (numeric)           
o	"NAME_SELLER_INDUSTRY": The industry of the seller (categorical)       
o	"CNT_PAYMENT": Term of previous credit at application of the previous application (numeric)                
o	"NAME_YIELD_GROUP": Grouped interest rate into small medium and high of the previous application (categorical)           
o	"PRODUCT_COMBINATION": Detailed product combination of the previous application (categorical)        
o	"DAYS_FIRST_DRAWING": Relative to application date of current application when was the first disbursement of the previous application (numeric)         
o	"DAYS_FIRST_DUE": Relative to application date of current application when was the first due supposed to be of the previous application (numeric)             
o	"DAYS_LAST_DUE_1ST_VERSION": Relative to application date of current application when was the first due of the previous application (numeric)  
o	"DAYS_LAST_DUE": Relative to application date of current application when was the last due date of the previous application (numeric)              
o	"DAYS_TERMINATION": Relative to application date of current application when was the expected termination of the previous application (numeric)           
o	"NFLAG_INSURED_ON_APPROVAL": Did the client requested insurance during the previous application (numeric)                    


4.	Data Science Process:

•	Data Preparation:
o	The first step in the data science process is data preparation, which involves cleaning and formatting the raw data to make it suitable for analysis. In this case, we have two datasets, “application_data.csv” and “previous_application.csv”. We will merge the two datasets based on the “SK_ID_CURR” column, which is a unique identifier for each loan application. We will also perform data cleaning, missing value imputation, and feature scaling.

•	Exploratory Data Analysis (EDA):
o	The next step is to perform exploratory data analysis (EDA) to gain insights into the data and identify patterns, trends, and relationships between the variables. We will use visualization tools such as histograms, scatter plots, and heatmaps to explore the data and identify any outliers, anomalies, or correlations.

•	Feature Engineering:
o	Once we have cleaned and explored the data, we will perform feature engineering to create new features or transform existing features to improve the performance of our model. Feature engineering can include techniques such as one-hot encoding, feature scaling, polynomial features, and feature selection.

•	Model Selection:
o	For the task of credit card fraud detection, we will use an autoencoder, which is an unsupervised deep learning model that can learn the underlying patterns in the data and detect anomalies or outliers. We will train the autoencoder on the normal (non-fraudulent) transactions and then use it to detect anomalies in the test data. We will also compare the performance of the autoencoder with other models such as logistic regression, decision trees, and random forests.

•	Model Evaluation:
o	The evaluation metric for an autoencoder model can vary depending on the specific use case or application. However, the most commonly used metric for evaluating the performance of an autoencoder is the mean squared error (MSE) or the root mean squared error (RMSE) between the input data and the output data produced by the autoencoder.

•	Model Deployment:
o	Finally, we will deploy our model in a production environment and integrate it into the existing credit card fraud detection system. We will also monitor the performance of our model over time and update it as necessary to ensure that it continues to detect new types of fraud.

Overall, the data science process for the Credit Card Fraud Detection involves data preparation, exploratory data analysis, feature engineering, model selection, model evaluation, and model deployment. The focus of this study is on building an autoencoder model for anomaly detection, which can help financial institutions to detect fraudulent transactions and prevent financial losses. By following this process, we can build an accurate and robust model that can detect anomalies in credit card transactions. The insights gained from the model can help financial institutions to improve their fraud detection strategies, reduce the risks associated with fraudulent transactions, and provide better services to their customers.
