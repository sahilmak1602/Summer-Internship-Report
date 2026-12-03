import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
st.set_page_config(page_title='Customer Spending',layout='wide')
st.title('Task 18 | Customer Spending Score')
@st.cache_resource
def train():
 d=pd.read_csv(Path(__file__).resolve().parents[1]/'Mall_Customers (1).csv'); d.Gender=d.Gender.map({'Male':0,'Female':1}); X=d.drop(columns=['CustomerID','Spending Score (1-100)']); y=d['Spending Score (1-100)']; a,b,c,e=train_test_split(X,y,test_size=.2,random_state=42); m=RandomForestRegressor(n_estimators=100,random_state=42); m.fit(a,c); return m,a,b,mean_squared_error(e,m.predict(b))
m,a,b,mse=train(); st.metric('Test MSE',f'{mse:.2f}'); st.metric('Test RMSE',f'{np.sqrt(mse):.2f}')
with st.form('customer'):
 gender=st.selectbox('Gender',['Male','Female']); age=st.slider('Age',18,70,30); income=st.slider('Annual income (thousand USD)',15,137,60); go=st.form_submit_button('Predict spending score')
if go: st.metric('Predicted spending score',f'{m.predict(pd.DataFrame([[int(gender=="Female"),age,income]],columns=a.columns))[0]:.2f} / 100')
st.subheader('Feature importance'); st.bar_chart(pd.Series(m.feature_importances_,index=a.columns))
if st.checkbox('Show SHAP explanation'):
 try:
  import shap
  explainer=shap.TreeExplainer(m); vals=explainer.shap_values(b); fig=plt.figure(); shap.summary_plot(vals,b,plot_type='bar',show=False); st.pyplot(plt.gcf()); plt.close('all')
 except Exception as exc: st.warning(f'SHAP unavailable: {exc}')
st.subheader('Batch prediction'); f=st.file_uploader('CSV with Gender, Age, Annual Income (k$)',type='csv')
if f:
 try:
  d=pd.read_csv(f); x=d[a.columns].copy(); x.Gender=x.Gender.replace({'Male':0,'Female':1}); x=x.apply(pd.to_numeric); assert x.Gender.isin([0,1]).all(); d['Predicted Spending Score']=m.predict(x); st.dataframe(d); st.download_button('Download predictions',d.to_csv(index=False),'predictions.csv')
 except Exception as exc: st.error(f'Invalid CSV: {exc}')
st.caption('Educational demo: small dataset and substantial error; demographic inputs may introduce bias.')
