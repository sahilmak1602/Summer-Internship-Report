import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
st.set_page_config(page_title='Hotel Booking',layout='wide')
st.title('Task 16 | Hotel Booking Cancellation')
@st.cache_data
def load():
 d=pd.read_csv(Path(__file__).resolve().parents[1]/'hotel_bookings.csv')
 for c in ['children','agent','company']: d[c]=d[c].fillna(0)
 d['country']=d.country.fillna(d.country.mode()[0])
 return d.drop_duplicates()
d=load()
features=['hotel','lead_time','adults','children','stays_in_weekend_nights','stays_in_week_nights','previous_cancellations','deposit_type','market_segment','adr','total_of_special_requests']
@st.cache_resource
def train(kind):
 X=d[features]; y=d.is_canceled
 a,b,c,e=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
 cats=X.select_dtypes(include='object').columns.tolist()
 prep=ColumnTransformer([('categories',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1),cats)],remainder='passthrough')
 model=make_pipeline(prep,RandomForestClassifier(n_estimators=200,min_samples_split=5,random_state=42,n_jobs=2) if kind=='Random Forest' else AdaBoostClassifier(n_estimators=100,random_state=42))
 model.fit(a,c); pred=model.predict(b)
 return model,accuracy_score(e,pred),f1_score(e,pred),confusion_matrix(e,pred)
st.caption('Demo uses 11 booking-time features, excluding outcome information. Metrics are recalculated and may differ from the original notebook.')
kind=st.selectbox('Model',['Random Forest','AdaBoost'])
with st.spinner('Training model (first run may take a minute)...'): model,acc,f1,cm=train(kind)
a,b=st.columns(2); a.metric('Test accuracy',f'{acc:.2%}'); b.metric('F1 score',f'{f1:.3f}')
with st.form('booking'):
 values={}
 cols=st.columns(3)
 for i,c in enumerate(features):
  with cols[i%3]:
   if d[c].dtype=='object': values[c]=st.selectbox(c.replace('_',' ').title(),sorted(d[c].unique()))
   elif c=='adr': values[c]=st.number_input('Average daily rate',min_value=0.,value=100.)
   else: values[c]=st.number_input(c.replace('_',' ').title(),min_value=0,value=int(d[c].median()))
 go=st.form_submit_button('Predict cancellation')
if go:
 x=pd.DataFrame([values],columns=features); p=model.predict_proba(x)[0,1]; st.metric('Estimated cancellation probability',f'{p:.1%}'); st.write('Predicted: Cancelled' if model.predict(x)[0] else 'Predicted: Not cancelled')
st.subheader('Confusion matrix'); st.dataframe(pd.DataFrame(cm,index=['Actual no','Actual yes'],columns=['Predicted no','Predicted yes']))
