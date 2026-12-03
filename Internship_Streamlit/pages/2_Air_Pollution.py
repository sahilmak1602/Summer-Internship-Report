import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu,f_oneway,chi2_contingency
from pathlib import Path
st.set_page_config(page_title='Air Pollution',layout='wide')
st.title('Task 17 | Air Pollution Statistical Analysis')
@st.cache_data
def load():
 d=pd.read_csv(Path(__file__).resolve().parents[1]/'city_day.csv').dropna(subset=['PM2.5','AQI']).copy(); d['Date']=pd.to_datetime(d.Date)
 d['Season']=d.Date.dt.month.map(lambda m:'Winter' if m in [12,1,2] else 'Summer' if m in [3,4,5] else 'Monsoon' if m in [6,7,8] else 'Post-Monsoon')
 d['City_Type']=np.where(d.City.isin(['Delhi','Mumbai','Kolkata','Chennai','Bengaluru','Hyderabad']),'Metropolitan','Rural'); return d
d=load(); st.caption('Rural is the original notebook label for all other cities, not an official rural classification. Tests use the full cleaned dataset.')
a,b=st.columns(2); a.metric('Cleaned records',len(d)); b.metric('Cities',d.City.nunique())
city=st.selectbox('City for chart',['All']+sorted(d.City.unique())); v=d if city=='All' else d[d.City==city]
fig,ax=plt.subplots(); sns.boxplot(data=v,x='Season',y='PM2.5',ax=ax); st.pyplot(fig); plt.close(fig)
fig,ax=plt.subplots(); sns.boxplot(data=d,x='City_Type',y='AQI',ax=ax); st.pyplot(fig); plt.close(fig)
fig,ax=plt.subplots(); sns.heatmap(pd.crosstab(d.AQI_Bucket,d.Season),annot=True,fmt='d',ax=ax); st.pyplot(fig); plt.close(fig)
g=lambda s:d.loc[d.Season==s,'PM2.5']; h=lambda s:d.loc[d.City_Type==s,'AQI']
results=[('Winter vs Summer','Mann–Whitney U',mannwhitneyu(g('Winter'),g('Summer')).pvalue),('Metro vs Rural','Mann–Whitney U',mannwhitneyu(h('Metropolitan'),h('Rural')).pvalue),('All seasons','ANOVA',f_oneway(*(g(s) for s in ['Winter','Summer','Monsoon','Post-Monsoon'])).pvalue),('AQI bucket vs Season','Chi-square',chi2_contingency(pd.crosstab(d.AQI_Bucket,d.Season))[1]),('AQI bucket vs City Type','Chi-square',chi2_contingency(pd.crosstab(d.AQI_Bucket,d.City_Type))[1])]
alpha=st.selectbox('Significance level',[.05,.01,.10]); st.dataframe(pd.DataFrame([(n,t,f'{p:.3g}' if p else 'Below numerical precision','Reject H0' if p<alpha else 'Fail to reject H0') for n,t,p in results],columns=['Comparison','Test','p-value','Decision']),hide_index=True)
st.caption('Significance does not establish causation; repeated daily observations may violate independence assumptions.')
