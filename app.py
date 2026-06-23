import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import time
import os

st.set_page_config(
    page_title="Mobile Segmentation & Recommendation",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');
* { font-family: 'Inter', sans-serif; }
html, body, [data-testid="stAppViewContainer"] { background-color: #0F0F1A; color: #E2E8F0; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1A1A2E 0%, #16213E 100%); border-right: 1px solid #2D2D4E; }
.main-title { font-size: 2.8rem; font-weight: 900; background: linear-gradient(135deg, #7C3AED, #3B82F6, #06B6D4); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; text-align: center; animation: fadeSlideDown 1s ease forwards; margin-bottom: 0.2rem; }
.subtitle { text-align: center; color: #94A3B8; font-size: 1rem; animation: fadeSlideDown 1.2s ease forwards; margin-bottom: 2rem; }
@keyframes fadeSlideDown { from { opacity: 0; transform: translateY(-30px); } to { opacity: 1; transform: translateY(0); } }
@keyframes fadeSlideUp { from { opacity: 0; transform: translateY(30px); } to { opacity: 1; transform: translateY(0); } }
@keyframes pulse-glow { 0%, 100% { box-shadow: 0 0 10px rgba(124,58,237,0.3); } 50% { box-shadow: 0 0 25px rgba(124,58,237,0.7), 0 0 50px rgba(59,130,246,0.3); } }
@keyframes shimmer { 0% { background-position: -1000px 0; } 100% { background-position: 1000px 0; } }
.metric-card { background: linear-gradient(135deg, #1E1E3A, #16213E); border: 1px solid #2D2D4E; border-radius: 16px; padding: 1.4rem; text-align: center; animation: fadeSlideUp 0.8s ease forwards, pulse-glow 3s ease-in-out infinite; transition: transform 0.3s ease, border-color 0.3s ease; }
.metric-card:hover { transform: translateY(-4px); border-color: #7C3AED; }
.metric-value { font-size: 2.2rem; font-weight: 800; background: linear-gradient(135deg, #7C3AED, #3B82F6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; }
.metric-label { font-size: 0.8rem; color: #94A3B8; margin-top: 0.3rem; text-transform: uppercase; letter-spacing: 1px; }
.segment-badge { display: inline-block; padding: 0.3rem 0.9rem; border-radius: 20px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.5px; animation: fadeSlideUp 0.6s ease forwards; }
.badge-premium { background: linear-gradient(135deg,#7C3AED,#5B21B6); color: #fff; }
.badge-budget { background: linear-gradient(135deg,#059669,#065F46); color: #fff; }
.badge-mid { background: linear-gradient(135deg,#2563EB,#1D4ED8); color: #fff; }
.badge-upper { background: linear-gradient(135deg,#D97706,#92400E); color: #fff; }
.rec-card { background: linear-gradient(135deg, #1E1E3A, #1A1A2E); border: 1px solid #2D2D4E; border-radius: 14px; padding: 1.2rem; margin-bottom: 0.8rem; animation: fadeSlideUp 0.5s ease forwards; transition: all 0.3s ease; }
.rec-card:hover { border-color: #7C3AED; transform: translateX(6px); background: linear-gradient(135deg, #2D2D4E, #1E1E3A); }
.section-header { font-size: 1.5rem; font-weight: 700; color: #E2E8F0; margin: 1.5rem 0 1rem; padding-bottom: 0.5rem; border-bottom: 2px solid; border-image: linear-gradient(90deg,#7C3AED,#3B82F6) 1; animation: fadeSlideUp 0.7s ease forwards; }
.stButton > button { background: linear-gradient(135deg, #7C3AED, #3B82F6) !important; color: white !important; border: none !important; border-radius: 10px !important; padding: 0.6rem 2rem !important; font-weight: 600 !important; font-size: 0.95rem !important; transition: all 0.3s ease !important; }
.stButton > button:hover { transform: scale(1.05) !important; box-shadow: 0 0 25px rgba(124,58,237,0.6) !important; }
.loading-bar { height: 3px; background: linear-gradient(90deg, #7C3AED, #3B82F6, #06B6D4, #7C3AED); background-size: 200% auto; animation: shimmer 2s linear infinite; border-radius: 2px; margin-bottom: 1rem; }
.insight-box { background: linear-gradient(135deg, rgba(124,58,237,0.1), rgba(59,130,246,0.1)); border: 1px solid rgba(124,58,237,0.3); border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 0.8rem; animation: fadeSlideUp 0.6s ease forwards; }
</style>
""", unsafe_allow_html=True)

BASE = os.path.dirname(os.path.abspath(__file__))

@st.cache_data
def load_data():
    df  = pd.read_csv(os.path.join(BASE, 'segmented_data.csv'))
    pdf = pd.read_csv(os.path.join(BASE, 'product_features.csv'))
    cos = np.load(os.path.join(BASE, 'cosine_sim.npy'))
    return df, pdf, cos

df, product_df, cos_sim = load_data()

SEGMENT_COLORS = {'Premium':'#7C3AED','Budget':'#059669','Mid-Range':'#2563EB','Upper Mid-Range':'#D97706'}

def apply_template(fig):
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(color='#E2E8F0', family='Inter'),
                      xaxis=dict(gridcolor='#2D2D4E', linecolor='#2D2D4E'),
                      yaxis=dict(gridcolor='#2D2D4E', linecolor='#2D2D4E'),
                      legend=dict(bgcolor='rgba(30,30,58,0.8)', bordercolor='#2D2D4E'))
    return fig

st.markdown('<div class="main-title">📱 Mobile Segmentation & Recommendation System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle"> E-Commerce Analytics & Intelligent Product Recommendation</div>', unsafe_allow_html=True)
st.markdown('<div class="loading-bar"></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🚀 Navigation")
    page = st.radio("", ["🏠 Overview","📊 EDA","🔵 Clustering","🤖 Recommendations","💡 Insights"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### 🎛️ Filters")
    sel_brands = st.multiselect("Brand", sorted(df['brand'].unique()), default=sorted(df['brand'].unique()))
    sel_countries = st.multiselect("Country", sorted(df['country'].unique()), default=sorted(df['country'].unique()))
    price_range = st.slider("Price Range (USD)", int(df['price_usd'].min()), int(df['price_usd'].max()), (180,1500))
    st.markdown("---")
    st.markdown('<div style="color:#94A3B8;font-size:0.8rem;text-align:center;">Built with ❤️ by Shailendar</div>', unsafe_allow_html=True)

filtered = df[df['brand'].isin(sel_brands) & df['country'].isin(sel_countries) & df['price_usd'].between(price_range[0], price_range[1])]

if page == "🏠 Overview":
    c1,c2,c3,c4 = st.columns(4)
    for col,(val,lab) in zip([c1,c2,c3,c4],[
        (f"{len(filtered):,}","Total Reviews"),
        (f"{filtered['brand'].nunique()}","Brands"),
        (f"{filtered['rating'].mean():.2f} ⭐","Avg Rating"),
        (f"${filtered['price_usd'].mean():.0f}","Avg Price")
    ]):
        col.markdown(f'<div class="metric-card"><div class="metric-value">{val}</div><div class="metric-label">{lab}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">📈 Segment Distribution</div>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    seg_counts = filtered['segment'].value_counts().reset_index()
    seg_counts.columns = ['Segment','Count']
    fig_pie = px.pie(seg_counts, names='Segment', values='Count', color='Segment',
                     color_discrete_map=SEGMENT_COLORS, hole=0.5, title='Product Segments')
    apply_template(fig_pie)
    fig_pie.update_traces(textfont_color='white', pull=[0.03]*4)
    c1.plotly_chart(fig_pie, use_container_width=True)

    brand_avg = filtered.groupby('brand')['rating'].mean().reset_index().sort_values('rating', ascending=True)
    fig_bar = px.bar(brand_avg, x='rating', y='brand', orientation='h',
                     color='rating', color_continuous_scale=['#2D2D4E','#7C3AED'], title='Avg Rating by Brand')
    apply_template(fig_bar)
    fig_bar.update_coloraxes(showscale=False)
    c2.plotly_chart(fig_bar, use_container_width=True)

    st.markdown('<div class="section-header">🌍 Reviews by Country</div>', unsafe_allow_html=True)
    country_counts = filtered['country'].value_counts().reset_index()
    country_counts.columns = ['Country','Count']
    fig_map = px.choropleth(country_counts, locations='Country', locationmode='country names',
                             color='Count', color_continuous_scale='Purples', title='Global Review Distribution')
    fig_map.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='#E2E8F0')
    fig_map.update_geos(bgcolor='rgba(0,0,0,0)', showocean=True, oceancolor='#0F0F1A',
                        showland=True, landcolor='#1A1A2E', showframe=False)
    st.plotly_chart(fig_map, use_container_width=True)

elif page == "📊 EDA":
    st.markdown('<div class="section-header">📊 Exploratory Data Analysis</div>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    fig_hist = px.histogram(filtered, x='price_usd', nbins=40, color_discrete_sequence=['#7C3AED'],
                             title='Price Distribution (USD)', marginal='box')
    apply_template(fig_hist)
    c1.plotly_chart(fig_hist, use_container_width=True)

    fig_rat = px.histogram(filtered, x='rating', color='sentiment',
                            color_discrete_map={'Positive':'#059669','Neutral':'#2563EB','Negative':'#DC2626'},
                            barmode='overlay', title='Rating Distribution by Sentiment', nbins=5)
    apply_template(fig_rat)
    c2.plotly_chart(fig_rat, use_container_width=True)

    c1,c2 = st.columns(2)
    fig_scatter = px.scatter(filtered.sample(min(3000,len(filtered))), x='price_usd', y='rating',
                              color='brand', size='engagement_score', hover_data=['model','segment'],
                              title='Price vs Rating (bubble = engagement)',
                              color_discrete_sequence=px.colors.qualitative.Vivid)
    apply_template(fig_scatter)
    c1.plotly_chart(fig_scatter, use_container_width=True)

    spec_cols = ['battery_life_rating','camera_rating','performance_rating','design_rating','display_rating']
    spec_avg = filtered[spec_cols].mean().reset_index()
    spec_avg.columns = ['Feature','Score']
    spec_avg['Feature'] = spec_avg['Feature'].str.replace('_rating','').str.replace('_',' ').str.title()
    fig_radar = go.Figure(go.Scatterpolar(r=spec_avg['Score'], theta=spec_avg['Feature'], fill='toself',
                                          line_color='#7C3AED', fillcolor='rgba(124,58,237,0.25)'))
    fig_radar.update_layout(title='Avg Feature Ratings (Radar)',
                             polar=dict(bgcolor='rgba(0,0,0,0)',
                                        radialaxis=dict(visible=True,color='#94A3B8',gridcolor='#2D2D4E'),
                                        angularaxis=dict(color='#E2E8F0',gridcolor='#2D2D4E')),
                             paper_bgcolor='rgba(0,0,0,0)', font_color='#E2E8F0')
    c2.plotly_chart(fig_radar, use_container_width=True)

    st.markdown('<div class="section-header">📆 Temporal Trends</div>', unsafe_allow_html=True)
    yearly = filtered.groupby('review_year').agg(reviews=('review_id','count'), avg_rating=('rating','mean')).reset_index()
    fig_line = make_subplots(specs=[[{"secondary_y": True}]])
    fig_line.add_trace(go.Bar(x=yearly['review_year'], y=yearly['reviews'], name='Reviews', marker_color='rgba(124,58,237,0.6)'), secondary_y=False)
    fig_line.add_trace(go.Scatter(x=yearly['review_year'], y=yearly['avg_rating'], name='Avg Rating', line=dict(color='#06B6D4',width=3), mode='lines+markers'), secondary_y=True)
    fig_line.update_layout(title='Reviews & Rating Trend by Year', paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)', font_color='#E2E8F0',
                            legend=dict(bgcolor='rgba(30,30,58,0.8)'))
    fig_line.update_xaxes(gridcolor='#2D2D4E')
    fig_line.update_yaxes(gridcolor='#2D2D4E')
    st.plotly_chart(fig_line, use_container_width=True)

    st.markdown('<div class="section-header">🔥 Correlation Heatmap</div>', unsafe_allow_html=True)
    num_cols = ['price_usd','rating','battery_life_rating','camera_rating','performance_rating',
                'design_rating','display_rating','engagement_score','spec_score']
    corr = filtered[num_cols].corr().round(2)
    fig_heat = px.imshow(corr, color_continuous_scale='RdBu_r', text_auto=True, title='Feature Correlation Heatmap')
    apply_template(fig_heat)
    st.plotly_chart(fig_heat, use_container_width=True)

elif page == "🔵 Clustering":
    st.markdown('<div class="section-header">🔵 K-Means Clustering (4 Segments)</div>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    for col,(seg,color) in zip([c1,c2,c3,c4], SEGMENT_COLORS.items()):
        cnt = len(filtered[filtered['segment']==seg])
        avg_p = filtered[filtered['segment']==seg]['price_usd'].mean()
        avg_r = filtered[filtered['segment']==seg]['rating'].mean()
        emoji = {'Premium':'💎','Budget':'💰','Mid-Range':'📱','Upper Mid-Range':'🔥'}[seg]
        col.markdown(f"""<div class="metric-card">
            <div style="font-size:1.5rem;">{emoji}</div>
            <div style="color:{color};font-weight:800;font-size:1.1rem;">{seg}</div>
            <div class="metric-value" style="font-size:1.4rem;">{cnt:,}</div>
            <div class="metric-label">Reviews</div>
            <div style="color:#94A3B8;font-size:0.8rem;margin-top:0.4rem;">${avg_p:.0f} avg | ⭐{avg_r:.2f}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    sample = filtered.sample(min(4000,len(filtered)), random_state=42)
    fig_3d = px.scatter_3d(sample, x='price_usd', y='rating', z='spec_score',
                            color='segment', color_discrete_map=SEGMENT_COLORS,
                            hover_data=['brand','model'], size_max=6, title='3D Cluster Visualization')
    fig_3d.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='#E2E8F0',
                          legend=dict(bgcolor='rgba(30,30,58,0.8)'),
                          scene=dict(bgcolor='rgba(15,15,26,0.9)',
                                     xaxis=dict(backgroundcolor='rgba(0,0,0,0)',gridcolor='#2D2D4E'),
                                     yaxis=dict(backgroundcolor='rgba(0,0,0,0)',gridcolor='#2D2D4E'),
                                     zaxis=dict(backgroundcolor='rgba(0,0,0,0)',gridcolor='#2D2D4E')))
    c1.plotly_chart(fig_3d, use_container_width=True)

    seg_feat = filtered.groupby('segment')[['price_usd','rating','spec_score','engagement_score']].mean().reset_index()
    cats = ['price_usd','rating','spec_score','engagement_score']
    cat_labels = ['Price','Rating','Spec Score','Engagement']
    fig_radar2 = go.Figure()
    for _,row in seg_feat.iterrows():
        vals = [(row[c]-filtered[c].min())/(filtered[c].max()-filtered[c].min()) for c in cats]
        vals += [vals[0]]
        fig_radar2.add_trace(go.Scatterpolar(r=vals, theta=cat_labels+[cat_labels[0]],
                                              name=row['segment'], fill='toself',
                                              line_color=SEGMENT_COLORS[row['segment']]))
    fig_radar2.update_layout(title='Segment Profiles (Radar)',
                              polar=dict(bgcolor='rgba(0,0,0,0)',
                                         radialaxis=dict(visible=True,color='#94A3B8',gridcolor='#2D2D4E',range=[0,1]),
                                         angularaxis=dict(color='#E2E8F0',gridcolor='#2D2D4E')),
                              paper_bgcolor='rgba(0,0,0,0)', font_color='#E2E8F0',
                              legend=dict(bgcolor='rgba(30,30,58,0.8)'))
    c2.plotly_chart(fig_radar2, use_container_width=True)

    st.markdown('<div class="section-header">📊 Segment Breakdown by Brand</div>', unsafe_allow_html=True)
    seg_brand = filtered.groupby(['brand','segment']).size().reset_index(name='count')
    fig_grouped = px.bar(seg_brand, x='brand', y='count', color='segment',
                          color_discrete_map=SEGMENT_COLORS, barmode='group', title='Segment Distribution by Brand')
    apply_template(fig_grouped)
    st.plotly_chart(fig_grouped, use_container_width=True)

    st.markdown('<div class="section-header">💰 Price Distribution per Segment</div>', unsafe_allow_html=True)
    fig_box = px.box(filtered, x='segment', y='price_usd', color='segment',
                      color_discrete_map=SEGMENT_COLORS, title='Price Spread by Segment', points='outliers')
    apply_template(fig_box)
    st.plotly_chart(fig_box, use_container_width=True)

elif page == "🤖 Recommendations":
    st.markdown('<div class="section-header">🤖 Product Recommendation Engine</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#94A3B8;margin-bottom:1.5rem;">Select a mobile model to get top 5 similar recommendations based on cosine similarity.</div>', unsafe_allow_html=True)

    models_list = sorted(product_df['model'].tolist())
    selected_model = st.selectbox("🔍 Select a Phone Model", models_list)

    if st.button("✨ Get Recommendations"):
        with st.spinner("Analyzing features..."):
            progress = st.progress(0)
            for i in range(100):
                time.sleep(0.008)
                progress.progress(i+1)

        idx = product_df[product_df['model']==selected_model].index[0]
        sim_scores = sorted(enumerate(cos_sim[idx]), key=lambda x: x[1], reverse=True)
        sim_scores = [s for s in sim_scores if s[0] != idx][:5]

        sel_info = df[df['model']==selected_model].iloc[0]
        seg = sel_info['segment']
        badge_map = {'Premium':'badge-premium','Budget':'badge-budget','Mid-Range':'badge-mid','Upper Mid-Range':'badge-upper'}
        badge_class = badge_map.get(seg,'badge-mid')

        st.markdown(f"""<div class="rec-card" style="border-color:{SEGMENT_COLORS.get(seg,'#7C3AED')};">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <div style="font-size:1.3rem;font-weight:800;color:#E2E8F0;">📱 {selected_model}</div>
                    <div style="color:#94A3B8;margin-top:0.3rem;">Selected Phone</div>
                </div>
                <div>
                    <span class="segment-badge {badge_class}">{seg}</span>
                    <div style="color:#E2E8F0;margin-top:0.5rem;">⭐ {sel_info['rating']:.2f} &nbsp;|&nbsp; ${sel_info['price_usd']:.0f}</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("### 🎯 Top 5 Similar Phones")
        rank_emojis = ['🥇','🥈','🥉','4️⃣','5️⃣']
        spec_cols = ['battery_life_rating','camera_rating','performance_rating','design_rating','display_rating']
        for rank,(rec_idx,score) in enumerate(sim_scores):
            rec_model = product_df.iloc[rec_idx]['model']
            rec_info  = df[df['model']==rec_model].iloc[0]
            rec_seg   = rec_info['segment']
            r_badge   = badge_map.get(rec_seg,'badge-mid')
            rec_specs = df[df['model']==rec_model][spec_cols].mean()
            st.markdown(f"""<div class="rec-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                    <div>
                        <div style="font-size:1.1rem;font-weight:700;">{rank_emojis[rank]} {rec_model}</div>
                        <div style="color:#94A3B8;font-size:0.85rem;margin-top:0.3rem;">
                            ⭐ {rec_info['rating']:.2f} &nbsp;|&nbsp; ${rec_info['price_usd']:.0f} &nbsp;|&nbsp;
                            🔋 {rec_specs['battery_life_rating']:.1f} &nbsp;|&nbsp;
                            📸 {rec_specs['camera_rating']:.1f} &nbsp;|&nbsp;
                            ⚡ {rec_specs['performance_rating']:.1f}
                        </div>
                    </div>
                    <div style="text-align:right;">
                        <span class="segment-badge {r_badge}">{rec_seg}</span>
                        <div style="color:#7C3AED;font-weight:700;font-size:1rem;margin-top:0.4rem;">{score*100:.1f}% match</div>
                    </div>
                </div>
                <div style="margin-top:0.7rem;background:#0F0F1A;border-radius:8px;height:6px;overflow:hidden;">
                    <div style="height:100%;width:{score*100:.1f}%;background:linear-gradient(90deg,#7C3AED,#3B82F6);border-radius:8px;"></div>
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">📊 Feature Comparison</div>', unsafe_allow_html=True)
    compare_models = st.multiselect("Compare up to 4 phones", models_list, default=models_list[:3], max_selections=4)
    if compare_models:
        spec_cols = ['battery_life_rating','camera_rating','performance_rating','design_rating','display_rating']
        comp_data = []
        for m in compare_models:
            row = df[df['model']==m][spec_cols].mean()
            row['model'] = m
            comp_data.append(row)
        comp_df2 = pd.DataFrame(comp_data)
        comp_melt = comp_df2.melt(id_vars='model', var_name='Feature', value_name='Score')
        comp_melt['Feature'] = comp_melt['Feature'].str.replace('_rating','').str.replace('_',' ').str.title()
        fig_comp = px.bar(comp_melt, x='Feature', y='Score', color='model', barmode='group',
                           title='Feature Comparison', color_discrete_sequence=px.colors.qualitative.Vivid)
        apply_template(fig_comp)
        st.plotly_chart(fig_comp, use_container_width=True)

elif page == "💡 Insights":
    st.markdown('<div class="section-header">💡 Business Insights & Findings</div>', unsafe_allow_html=True)
    insights = [
        ("🏆 Premium Segment Dominates Quality", f"Premium phones avg ⭐4.71 rating with highest engagement scores ({filtered[filtered['segment']=='Premium']['engagement_score'].mean():.1f}), making them the top performers."),
        ("💰 Price ≠ Rating Correlation", f"Pearson correlation between price and rating is {filtered['price_usd'].corr(filtered['rating']):.3f} — nearly zero, indicating customers judge phones on specs and experience, not price alone."),
        ("📸 Camera Drives Satisfaction", "Camera rating shows the strongest correlation with overall rating among all spec features, suggesting camera quality is the #1 purchase driver."),
        ("🌍 USA & Brazil Lead Reviews", "USA and Brazil each account for ~12.8% of all reviews, followed by UAE, Australia, and UK — showing strong global adoption."),
        ("📱 Samsung & Apple Lead Ratings", "Samsung and Apple consistently score above average ratings across all segments, while Realme captures the budget market with competitive specs."),
        ("🔋 Battery Life Underperforms", f"Battery life has the lowest avg rating ({filtered['battery_life_rating'].mean():.2f}/5) across all brands — a clear opportunity for improvement."),
        ("📈 2023 Peak Reviews", "Review volume peaked in 2023, indicating strong consumer engagement post-pandemic."),
        ("✅ Verified Purchases More Positive", f"Verified purchase reviews avg ⭐{filtered[filtered['verified_purchase']==True]['rating'].mean():.2f} vs non-verified ⭐{filtered[filtered['verified_purchase']==False]['rating'].mean():.2f}."),
    ]
    for title, body in insights:
        st.markdown(f"""<div class="insight-box">
            <div style="font-weight:700;color:#E2E8F0;margin-bottom:0.4rem;">{title}</div>
            <div style="color:#94A3B8;font-size:0.9rem;">{body}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">📊 Top 10 Highest Rated Models</div>', unsafe_allow_html=True)
    top_models = df.groupby('model').agg(avg_rating=('rating','mean'), avg_price=('price_usd','mean'),
                                          reviews=('review_id','count'), segment=('segment','first')).reset_index()
    top_models = top_models.sort_values('avg_rating', ascending=False).head(10)
    fig_top = px.bar(top_models, x='avg_rating', y='model', orientation='h', color='segment',
                      color_discrete_map=SEGMENT_COLORS, hover_data=['avg_price','reviews'],
                      title='Top 10 Models by Avg Rating')
    apply_template(fig_top)
    st.plotly_chart(fig_top, use_container_width=True)

    st.markdown('<div class="section-header">📋 Segment Summary Table</div>', unsafe_allow_html=True)
    summary = filtered.groupby('segment').agg(
        Reviews=('review_id','count'), Avg_Price=('price_usd','mean'),
        Avg_Rating=('rating','mean'), Avg_Spec_Score=('spec_score','mean'),
        Avg_Engagement=('engagement_score','mean')
    ).round(2).reset_index()
    st.dataframe(summary.style.background_gradient(cmap='Purples', subset=['Avg_Rating','Avg_Spec_Score']),
                 use_container_width=True, hide_index=True)
