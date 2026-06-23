📱 Mobile Product Segmentation & Recommendation System

 Domain: E-Commerce Analytics & Intelligent Product Recommendation


🧠 Project Overview

An end-to-end Machine Learning pipeline that:


Cleans and preprocesses 50,000 global mobile reviews
Segments products into 4 clusters (Premium, Mid-Range, Upper Mid-Range, Budget) using K-Means
Recommends similar phones using Cosine Similarity
Visualizes everything in a dark-mode interactive Streamlit app



🗂️ Project Structure

mobile_project/
├── app.py                             # Main Streamlit application
├── Mobile_Reviews_Sentiment_null.csv  # Raw dataset
├── cleaned_data.csv                   # Preprocessed dataset
├── segmented_data.csv                 # Dataset with cluster labels
├── product_features.csv               # Product-level aggregated features
├── cosine_sim.npy                     # Cosine similarity matrix
├── kmeans.pkl                         # Trained K-Means model
├── scaler.pkl                         # StandardScaler
├── labels_map.pkl                     # Cluster label mapping
├── requirements.txt                   # Python dependencies
└── .streamlit/config.toml             # Dark theme configuration


⚙️ Setup & Run

bash# 1. Clone the repository
git clone https://github.com/shailendar445/mobile-segmentation-recommendation.git
cd mobile-segmentation-recommendation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Streamlit app
python -m streamlit run app.py


📊 App Pages

PageDescription🏠 OverviewMetric cards, segment pie chart, global review map📊 EDAPrice distribution, rating analysis, correlation heatmap, radar chart🔵 Clustering3D cluster plot, segment profiles, brand breakdown🤖 RecommendationsCosine similarity-based phone recommender💡 Insights8 business insights + top models + segment summary


🔍 Approach

1. Data Collection


Imported 50,000 mobile reviews in CSV format
Loaded into Pandas DataFrame


2. Data Preprocessing


Handled missing values (price, rating, sentiment)
Removed duplicate records
Feature engineering: engagement score, spec score
Encoded categorical variables, standardized features


3. Exploratory Data Analysis (EDA)


Analyzed product distribution across brands and countries
Explored price vs rating relationships
Identified top and low rated products
Performed correlation analysis


4. Clustering (K-Means)


Applied K-Means with 4 clusters
Segments: Premium, Mid-Range, Upper Mid-Range, Budget
Visualized clusters in 3D and radar charts


5. Recommendation System


Built cosine similarity-based recommendation engine
Recommends top 5 similar phones based on features
Features used: price, rating, battery, camera, performance, design, display


6. Streamlit Application


5-page dark mode interactive dashboard
Animations, hover effects, gradient UI
Sidebar filters for brand, country, price range



📈 Results


✅ Clean and preprocessed dataset (50,000 rows)
✅ 4 distinct product segments identified
✅ Cosine similarity recommendation engine
✅ Interactive dark-mode Streamlit app
✅ Business insights generated



🛠️ Tech Stack

ToolPurposePythonCore programmingPandasData manipulationScikit-learnK-Means, Scaler, Cosine SimilarityPlotlyInteractive visualizationsStreamlitWeb app deploymentNumPyMatrix operations


👤 Author

Shailendar 

GitHub: @shailendar445
