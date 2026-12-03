import streamlit as st
st.set_page_config(page_title='Internship Projects', layout='wide')
st.title('Summer Internship | Data Science & Machine Learning')
st.write('Choose one of the three projects from the sidebar.')
st.page_link('pages/1_Hotel_Booking.py',label='Task 16 — Hotel booking cancellation')
st.page_link('pages/2_Air_Pollution.py',label='Task 17 — Air pollution analysis')
st.page_link('pages/3_Customer_Spending.py',label='Task 18 — Customer spending score')
