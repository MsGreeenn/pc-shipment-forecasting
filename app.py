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

def experiment(df, vendor, scope, lags, extra, season, methods, horizon, alpha, depth, leaf, future_horizon=1):
    extended = df.reindex(pd.period_range(df.index.min(),df.index.max()+1,freq='Q'))
    panel = build_features(extended,lags,extra)
    features = [c for c in panel if c not in ['period','y','baseline','vendor','season']]
    if season: features.append('season')
    if scope=='All six vendors': features.append('vendor')
    if scope=='Selected vendor only': panel=panel[panel.vendor==vendor]
    usable=panel.dropna(subset=features+['y'])
    periods=df.index[-horizon:]
    results=[]; forecasts={}; skipped=[]
    for p in periods:
        test=panel[(panel.period==p)&(panel.vendor==vendor)].dropna(subset=features+['baseline'])
        train=usable[usable.period<p]
        if test.empty or test.y.isna().any() or len(train)<20:
            skipped.append(str(p)); continue
        preds={'Seasonal Naive':float(test.baseline.iloc[0])}
        for name in methods:
            if name=='Seasonal Naive': continue
            model=make_model(name,features,alpha,depth,leaf)
            model.fit(train[features],train.y)
            preds[name]=float(model.predict(test[features])[0])
        results.extend({'Quarter':str(p),'Model':name,'Actual':float(test.y.iloc[0]),'Prediction':pred} for name,pred in preds.items())
    # Fit once on observed history; recursively forecast all six vendors.
    # Each model maintains its own future history, including competitor inputs.
    future_rows=[]
    for name in ['Seasonal Naive']+list(methods):
        history=df.copy()
        fitted={}
        if name!='Seasonal Naive':
            full=build_features(df,lags,extra).dropna(subset=features+['y'])
            groups=['global'] if scope=='All six vendors' else VENDORS
            for group in groups:
                train=full if group=='global' else full[full.vendor==group]
                if len(train)<20: continue
                model=make_model(name,features,alpha,depth,leaf)
                model.fit(train[features],train.y)
                fitted[group]=model
        for step in range(1,future_horizon+1):
            p=df.index.max()+step
            history=history.reindex(history.index.append(pd.PeriodIndex([p],freq='Q')))
            if name=='Seasonal Naive':
                history.loc[p,VENDORS]=history.loc[p-4,VENDORS].values
            else:
                inputs=build_features(history,lags,extra)
                inputs=inputs[inputs.period==p].dropna(subset=features)
                for v in VENDORS:
                    model=fitted.get('global' if scope=='All six vendors' else v)
                    row=inputs[inputs.vendor==v]
                    if model is not None and not row.empty:
                        history.loc[p,v]=max(0.,float(model.predict(row[features])[0]))
            value=history.loc[p,vendor]
            if pd.notna(value):
                future_rows.append({'Quarter':str(p),'Model':name,'Forecast (million)':float(value)})
            else:
                skipped.append(f'{p} ({name}: future inputs unavailable)')
    return pd.DataFrame(results),pd.DataFrame(future_rows,columns=['Quarter','Model','Forecast (million)']),skipped

def combined_forecast_chart(data, vendor, res, fc, horizon):
    """Keep historical evaluation and recursive projections visually distinct."""
    history_periods = data.index[-horizon:]
    cutoff = data.index.max()
    future_periods = pd.PeriodIndex(fc['Quarter'], freq='Q') if not fc.empty else pd.PeriodIndex([], freq='Q')
    end = max(cutoff, future_periods.max()) if len(future_periods) else cutoff
    periods = pd.period_range(history_periods.min(), end, freq='Q')
    labels = periods.astype(str).tolist()
    positions = {q: i for i, q in enumerate(labels)}
    colors = {'Seasonal Naive':'#69BDF5', 'Ridge':'#387CF4', 'Random Forest':'#F4A6D7', 'SVR':'#32B69B'}
    fig = go.Figure()
    fig.add_scatter(x=[positions[str(q)] for q in history_periods],
                    y=data[vendor].reindex(history_periods).tolist(), name='Actual',
                    mode='lines+markers', line=dict(color='#FF4545', width=3.5), connectgaps=False,
                    customdata=history_periods.astype(str).tolist(), hovertemplate='%{customdata}: %{y:.3f}M')
    for name, color in colors.items():
        back = res[res['Model']==name] if not res.empty else pd.DataFrame()
        fut = fc[fc['Model']==name] if not fc.empty else pd.DataFrame()
        if not back.empty:
            values = back.set_index('Quarter')['Prediction'].reindex(history_periods.astype(str))
            fig.add_scatter(x=[positions[str(q)] for q in history_periods], y=values.tolist(),
                            name=name, legendgroup=name, mode='lines+markers',
                            line=dict(color=color,width=2.5),connectgaps=False,
                            customdata=history_periods.astype(str).tolist(), hovertemplate='%{customdata}: %{y:.3f}M')
        if not fut.empty:
            future_labels = periods[periods>cutoff].astype(str).tolist()
            values = fut.set_index('Quarter')['Forecast (million)'].reindex(future_labels)
            # Start future forecasts at the actual cutoff, not a historical prediction.
            fig.add_scatter(x=[positions[str(cutoff)]]+[positions[q] for q in future_labels],
                            y=[data.loc[cutoff,vendor]]+values.tolist(), name=name+' (future)',
                            legendgroup=name, showlegend=back.empty, mode='lines+markers',
                            line=dict(color=color,dash='dash',width=2.5),connectgaps=False,
                            customdata=[str(cutoff)+' (actual anchor)']+future_labels, hovertemplate='%{customdata}: %{y:.3f}M')
    if end>cutoff:
        boundary = positions[str(cutoff)]+0.5
        fig.add_vrect(x0=boundary,x1=len(labels)-0.5,fillcolor='#6495ED',opacity=.10,line_width=0,layer='below')
        fig.add_vline(x=boundary,line_dash='dot',line_color='#999999')
        fig.add_annotation(x=boundary,y=1.04,yref='paper',text='Future forecast →',showarrow=False,xanchor='left')
    fig.update_xaxes(tickmode='array',tickvals=list(range(len(labels))),ticktext=labels,range=[-0.35,len(labels)-0.65],title='Quarter')
    fig.update_layout(yaxis_title='PC shipments (million units)',legend_title='Model',margin=dict(t=55),hovermode='x')
    return fig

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
        future_horizon=st.selectbox('Future forecast horizon (quarters)',[1,2,4,8],index=0)
        a,b,c=st.columns(3)
        alpha=a.selectbox('Ridge alpha',[.1,1.,10.,100.])
        depth=b.selectbox('RF max depth',[3,6,None])
        leaf=c.selectbox('RF minimum leaf size',[2,5,10],index=2)
        run=st.form_submit_button('Run experiment')
    if run:
        with st.spinner('Running expanding-window backtest...'):
            res,fc,skipped=experiment(data,vendor,scope,lags,extra,season,methods,horizon,alpha,depth,leaf,future_horizon)
        st.session_state['experiment_result_combined']=(vendor,data.to_csv(),res,fc,skipped,horizon)
    saved=st.session_state.get('experiment_result_combined')
    valid=saved is not None and saved[0]==vendor and saved[1]==data.to_csv()
    if valid:
        _,_,res,fc,skipped,saved_horizon=saved
        if skipped: st.warning('Unavailable quarters (missing features or insufficient history): '+', '.join(skipped))
        if not res.empty:
            res=res.assign(Error=res.Prediction-res.Actual)
            scores=res.groupby('Model').Error.agg(MAE=lambda x:x.abs().mean(),RMSE=lambda x:np.sqrt((x*x).mean()),N='size').sort_values('MAE')
            scores['MAE gain (%)']=100*(1-scores.MAE/scores.loc['Seasonal Naive','MAE']) if scores.loc['Seasonal Naive','MAE']>0 else np.nan
            st.dataframe(scores.round(4))
            st.plotly_chart(px.bar(scores.reset_index(),x='Model',y=['MAE','RMSE'],barmode='group'),use_container_width=True)
            st.download_button('Download backtest CSV',res.to_csv(index=False),'backtest.csv')
        if not res.empty or not fc.empty:
            st.subheader('Historical backtest and future shipment forecasts')
            st.plotly_chart(combined_forecast_chart(data, vendor, res, fc, saved_horizon), use_container_width=True)
            st.caption('Solid model lines: rolling one-quarter backtest. Dashed model lines: recursive future forecasts from the last observed data cutoff. MAE and RMSE above apply only to the historical backtest.')
        if not fc.empty:
            st.subheader('Future shipment forecasts')
            st.dataframe(fc.pivot(index='Quarter',columns='Model',values='Forecast (million)').sort_index().round(3))
            st.download_button('Download future forecasts',fc.to_csv(index=False),'future_forecasts.csv')
            st.caption('Recursive forecasts use earlier predictions as inputs, including predicted competitor shipments. One-quarter backtest scores do not measure multi-quarter accuracy.')
        st.caption('Exploratory backtest: parameters are user-selected, not independently tuned. All models use identical available evaluation quarters. Publication delays are not modeled.')
    else: st.info('Run an experiment for the selected vendor.')
with tab3:
    st.header('Production planning simulator')
    saved=st.session_state.get('experiment_result_combined')
    if saved is None or saved[0]!=vendor or saved[1]!=data.to_csv() or saved[3].empty:
        st.info('Run Tab 2 first to obtain a forecast for this vendor.')
    else:
        fc=saved[3]
        target=st.selectbox('Planning quarter',sorted(fc.Quarter.unique()))
        options=fc[fc.Quarter==target].set_index('Model')['Forecast (million)']
        selected=st.selectbox('Forecast model',list(options.index),key='planning_model')
        forecast=float(options.loc[selected])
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
