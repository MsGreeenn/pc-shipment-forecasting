from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

st.set_page_config(page_title='PC Market Intelligence', layout='wide')
VENDORS = ['Lenovo', 'HP Inc.', 'Dell', 'Apple', 'Asus', 'Acer']
@st.cache_data
def load_data(source):
    df = pd.read_excel(source).rename(columns={'Unnamed: 0':'Quarter'})
    df['Quarter'] = pd.PeriodIndex(df['Quarter'].str.replace(r'Q([1-4])\s+(\d{4})', r'\2Q\1', regex=True), freq='Q')
    df = df.set_index('Quarter').sort_index()
    df = df.apply(pd.to_numeric, errors='coerce')
    return df.reindex(pd.period_range(df.index.min(), df.index.max(), freq='Q'))

st.title('PC Market Intelligence & Forecasting')
upload = st.sidebar.file_uploader('Upload shipment workbook', type=['xlsx'])
files = sorted(Path(__file__).parent.glob('personal_computer*.xlsx'))
if upload is None and not files:
    st.info('Upload the original Excel workbook to begin.')
    st.stop()
try:
    data = load_data(upload if upload is not None else str(files[0]))
    if not set(VENDORS).issubset(data.columns):
        raise ValueError('Required vendor columns are missing.')
except Exception as e:
    st.error(str(e)); st.stop()
vendor = st.sidebar.selectbox('Target vendor', VENDORS, index=2)
# Each feature is calculated using information strictly before the target quarter.
def build_features(df, n_lags, extra):
    rows = []
    for v in VENDORS:
        s = df[v]
        f = pd.DataFrame({'y':s, 'vendor':v, 'season':df.index.quarter.astype(str)}, index=df.index)
        for i in range(1, n_lags+1):
            f[f'lag{i}'] = s.shift(i)
        f['baseline'] = s.shift(4)
        if 'Growth' in extra:
            f['qoq'] = s.shift(1)/s.shift(2)-1
            f['yoy'] = s.shift(1)/s.shift(5)-1
        if 'Rolling statistics' in extra:
            f['mean4'] = s.shift(1).rolling(4).mean()
            f['std4'] = s.shift(1).rolling(4).std()
        if 'Competitor shipments' in extra:
            for c in ['Lenovo','HP Inc.','Dell']:
                f[f'prior_{c}'] = df[c].shift(1)
        rows.append(f.rename_axis('period').reset_index())
    return pd.concat(rows, ignore_index=True).replace([np.inf,-np.inf],np.nan)

def make_model(name, features, alpha, depth, leaf):
    cats = [c for c in ['vendor','season'] if c in features]
    nums = [c for c in features if c not in cats]
    prep = ColumnTransformer([('numeric', StandardScaler(), nums), ('category',OneHotEncoder(handle_unknown='ignore'),cats)])
    estimator = {'Ridge':Ridge(alpha=alpha),'Random Forest':RandomForestRegressor(n_estimators=200,max_depth=depth,min_samples_leaf=leaf,random_state=42,n_jobs=-1),'SVR':SVR(C=10,epsilon=.1)}[name]
    return make_pipeline(prep, estimator)

def experiment(df, vendor, scope, lags, extra, season, methods, horizon, alpha, depth, leaf):
    extended = df.reindex(pd.period_range(df.index.min(),df.index.max()+1,freq='Q'))
    panel = build_features(extended,lags,extra)
    features = [c for c in panel if c not in ['period','y','baseline','vendor','season']]
    if season: features.append('season')
    if scope=='All six vendors': features.append('vendor')
    if scope=='Selected vendor only': panel=panel[panel.vendor==vendor]
    usable=panel.dropna(subset=features+['y'])
    periods=df.index[-horizon:]
    results=[]; forecasts={}; skipped=[]
    for p in list(periods)+[df.index.max()+1]:
        test=panel[(panel.period==p)&(panel.vendor==vendor)].dropna(subset=features+['baseline'])
        train=usable[usable.period<p]
        future=p>df.index.max()
        if test.empty or (not future and test.y.isna().any()) or len(train)<20:
            skipped.append(str(p)); continue
        preds={'Seasonal Naive':float(test.baseline.iloc[0])}
        for name in methods:
            if name=='Seasonal Naive': continue
            model=make_model(name,features,alpha,depth,leaf)
            model.fit(train[features],train.y)
            preds[name]=float(model.predict(test[features])[0])
        if future: forecasts=preds
        else:
            results.extend({'Quarter':str(p),'Model':name,'Actual':float(test.y.iloc[0]),'Prediction':pred} for name,pred in preds.items())
    return pd.DataFrame(results),forecasts,skipped

tab1,tab2,tab3=st.tabs(['Market Intelligence','ML Forecasting Lab','Business Planning'])
with tab1:
    st.header('Market overview')
    chosen=st.multiselect('Compare vendors',VENDORS,default=['Dell','Lenovo','HP Inc.'])
    start,end=st.select_slider('Quarter range',options=[str(p) for p in data.index],value=(str(data.index.min()),str(data.index.max())))
    view=data.loc[pd.Period(start):pd.Period(end)]
    last=view[vendor].dropna()
    a,b,c=st.columns(3)
    a.metric('Latest observed shipments',f'{last.iloc[-1]:.2f}M' if len(last) else 'N/A')
    b.metric('Calendar quarters',len(view))
    c.metric('Observed vendor quarters',len(last))
    if chosen:
        trend=view[chosen].copy(); trend.index=trend.index.astype(str)
        st.plotly_chart(px.line(trend,labels={'value':'Million PCs','index':'Quarter','variable':'Vendor'}),use_container_width=True)
        growth=data[chosen].pct_change(4,fill_method=None).loc[view.index]*100; growth.index=growth.index.astype(str)
        st.plotly_chart(px.line(growth,title='Year-over-year growth (%)'),use_container_width=True)
    seasonal=pd.DataFrame({'Quarter':view.index.quarter,'Shipments':view[vendor].values})
    st.plotly_chart(px.box(seasonal,x='Quarter',y='Shipments',title=f'{vendor}: seasonality'),use_container_width=True)
    st.subheader('Coverage and data quality')
    st.dataframe(pd.DataFrame({'Observed':view.count(),'Missing':view.isna().sum()}))
    st.caption('Missing values remain missing. Market shares are not calculated because coverage of Others and omitted vendors is not verified.')
with tab2:
    st.header('Forecasting experiment')
    with st.form('experiment'):
        scope=st.radio('Training strategy',['Selected vendor only','All six vendors'],index=1,horizontal=True)
        methods=st.multiselect('Additional models',['Ridge','Random Forest','SVR'],default=['Ridge','Random Forest'])
        lags=st.slider('Number of quarterly lags',1,8,4)
        season=st.checkbox('Include quarter of year',value=True)
        extra=st.multiselect('Additional features',['Growth','Rolling statistics','Competitor shipments'])
        horizon=st.selectbox('Backtest window (quarters)',[4,8,12],index=1)
        a,b,c=st.columns(3)
        alpha=a.selectbox('Ridge alpha',[.1,1.,10.,100.])
        depth=b.selectbox('RF max depth',[3,6,None])
        leaf=c.selectbox('RF minimum leaf size',[2,5,10],index=2)
        run=st.form_submit_button('Run experiment')
    if run:
        with st.spinner('Running expanding-window backtest...'):
            res,fc,skipped=experiment(data,vendor,scope,lags,extra,season,methods,horizon,alpha,depth,leaf)
        st.session_state['experiment_result']=(vendor,data.to_csv(),res,fc,skipped,str(data.index.max()+1))
    saved=st.session_state.get('experiment_result')
    valid=saved is not None and saved[0]==vendor and saved[1]==data.to_csv()
    if valid:
        _,_,res,fc,skipped,target=saved
        if skipped: st.warning('Unavailable quarters (missing features or insufficient history): '+', '.join(skipped))
        if not res.empty:
            res=res.assign(Error=res.Prediction-res.Actual)
            scores=res.groupby('Model').Error.agg(MAE=lambda x:x.abs().mean(),RMSE=lambda x:np.sqrt((x*x).mean()),N='size').sort_values('MAE')
            scores['MAE gain (%)']=100*(1-scores.MAE/scores.loc['Seasonal Naive','MAE']) if scores.loc['Seasonal Naive','MAE']>0 else np.nan
            st.dataframe(scores.round(4))
            st.plotly_chart(px.bar(scores.reset_index(),x='Model',y=['MAE','RMSE'],barmode='group'),use_container_width=True)
            fig=px.line(res,x='Quarter',y='Prediction',color='Model',markers=True)
            actual=res.drop_duplicates('Quarter'); fig.add_scatter(x=actual.Quarter,y=actual.Actual,name='Actual',line=dict(color='black',dash='dash'))
            st.plotly_chart(fig,use_container_width=True)
            st.download_button('Download backtest CSV',res.to_csv(index=False),'backtest.csv')
        if fc:
            st.subheader(f'Next-quarter forecast: {target}')
            st.dataframe(pd.DataFrame({'Model':list(fc),'Forecast (million)':list(fc.values())}))
        st.caption('Exploratory backtest: parameters are user-selected, not independently tuned. All models use identical available evaluation quarters. Publication delays are not modeled.')
    else: st.info('Run an experiment for the selected vendor.')
with tab3:
    st.header('Production planning simulator')
    saved=st.session_state.get('experiment_result')
    if saved is None or saved[0]!=vendor or saved[1]!=data.to_csv() or not saved[3]:
        st.info('Run Tab 2 first to obtain a forecast for this vendor.')
    else:
        fc=saved[3]; target=saved[5]
        selected=st.selectbox('Forecast model',list(fc),key='planning_model')
        forecast=fc[selected]
        st.metric(f'{vendor} forecast for {target}',f'{forecast:.3f}M')
        scenario=st.slider('Shipment scenario adjustment (%)',-30,30,0)
        demand=max(0.,forecast*(1+scenario/100))
        production=st.number_input('Planned production (million PCs)',min_value=0.,value=max(0.,float(forecast)),step=.1,key=f'production_{vendor}_{selected}_{target}')
        a,b=st.columns(2)
        surplus_cost=a.number_input('Surplus cost ($/PC)',min_value=0.,value=40.)
        shortage_cost=b.number_input('Shortfall cost ($/PC)',min_value=0.,value=100.)
        surplus=max(production-demand,0); shortage=max(demand-production,0)
        a,b,c=st.columns(3)
        a.metric('Potential surplus',f'{surplus:.3f}M')
        b.metric('Potential shortfall',f'{shortage:.3f}M')
        c.metric('Scenario mismatch cost',f'${surplus*surplus_cost+shortage*shortage_cost:.2f}M')
        grid=np.linspace(0,max(demand,production,1)*1.5,150)
        costs=np.maximum(grid-demand,0)*surplus_cost+np.maximum(demand-grid,0)*shortage_cost
        fig=go.Figure(go.Scatter(x=grid,y=costs,name='Mismatch cost')); fig.add_vline(x=production,line_dash='dash'); fig.update_layout(xaxis_title='Production (million PCs)',yaxis_title='Scenario cost ($ million)')
        st.plotly_chart(fig,use_container_width=True)
        st.caption('Illustrative assumptions, not actual company costs or inventory. Shipments are used as a planning proxy, not end-user demand. Scenario adjustments are not prediction intervals.')
