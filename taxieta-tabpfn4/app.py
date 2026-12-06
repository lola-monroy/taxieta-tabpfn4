"""TaxiETA: an offline explorer of measured context-budget trade-offs."""
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.optimizer import recommend

OUT = Path(__file__).resolve().parent / 'output'
COLORS = {'TabPFN-4': '#101075', 'LightGBM': '#8993A8'}
NAMES = {'tabpfn4': 'TabPFN-4', 'lightgbm': 'LightGBM'}
st.set_page_config(page_title='TaxiETA | Context Lab', page_icon='🚕', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1150px; padding-top: 3rem; padding-bottom: 4rem;}
.eyebrow {color:#101075; font-size:.78rem; font-weight:700; letter-spacing:.16em;}
.hero {background:#F8F8FB; border:1px solid #DFE1EB; border-left:5px solid #101075; border-radius:6px; padding:30px 32px; margin:16px 0 24px; color:#101075;}
.hero strong {font-size:1.55rem; color:#101075;}
[data-testid="stMetric"] {background:#F8F8FB; border:1px solid #DFE1EB; padding:16px; border-radius:6px;}
[data-testid="stMetricValue"] {color:#101075;}
h1,h2,h3 {color:#101075;}
[data-testid="stMetricLabel"] {color:#45476C;}
.hero {line-height:1.65;}
.hero strong {font-size:clamp(1.45rem, 3vw, 2.15rem); letter-spacing:-.035em;}
</style>''', unsafe_allow_html=True)

def budget(n):
    return f'{n/1e6:g}M' if n >= 1e6 else f'{n/1000:g}K'

def chart(fig, height=350):
    fig.update_layout(template='plotly_white', paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF', height=height, margin=dict(l=12,r=12,t=25,b=15), legend_title_text='',
                      legend=dict(orientation='h', y=1.12, x=0), font=dict(size=13, color="#101075"))
    fig.update_xaxes(gridcolor="#ECECF3", zerolinecolor="#DFE1EB")
    fig.update_yaxes(gridcolor="#ECECF3", zerolinecolor="#DFE1EB")
    st.plotly_chart(fig, width='stretch', config={'displaylogo':False})

st.markdown('<div class="eyebrow">PRIOR LABS ADVENT CHALLENGE</div>', unsafe_allow_html=True)
st.title('TaxiETA — When are 10 million rows worth it?')
st.caption('How much historical taxi data does TabPFN-4 need to predict trip duration accurately?')
if not (OUT/'metrics.csv').exists():
    st.error('Missing output/metrics.csv. Restore the benchmark CSVs or run the benchmark first.')
    st.stop()
m = pd.read_csv(OUT/'metrics.csv').sort_values(['model','train_rows'])
s = pd.read_csv(OUT/'segments.csv') if (OUT/'segments.csv').exists() else pd.DataFrame()
t = m[m.model=='tabpfn4'].set_index('train_rows')
if {100000,1000000,10000000}.issubset(t.index):
    small, mid, large = (t.loc[n] for n in (100000,1000000,10000000))
    gain = small.mae_min-large.mae_min
    captured = (small.mae_min-mid.mae_min)/gain*100 if gain>0 else None
    if captured is not None:
        st.markdown(f'<div class="hero"><strong>1 million rows is enough for most of the accuracy improvement.</strong><br>Increasing the training data from 100K to 1M rows achieves {captured:.0f}% of the reduction in average prediction error seen at 10M rows, using only {mid.elapsed_sec/large.elapsed_sec*100:.1f}% of the 10M benchmark runtime.</div>',unsafe_allow_html=True)
    a,b,c = st.columns(3)
    a.metric('Largest TabPFN-4 context', '10M rows')
    b.metric('Lowest TabPFN-4 MAE', f'{t.mae_min.min():.3f} min')
    c.metric('1M benchmark runtime', f'{mid.elapsed_sec:.1f} s')

story, advisor, evidence = st.tabs(['01 / Findings','02 / Budget advisor','03 / Evidence'])
view=m.assign(Model=m.model.map(NAMES), Budget=m.train_rows.map(budget))
with story:
    st.subheader('Accuracy improves. Returns diminish.')
    left,right=st.columns(2)
    with left:
        chart(px.line(view,x='Budget',y='mae_min',color='Model',markers=True,color_discrete_map=COLORS,
                      category_orders={'Budget':['100K','1M','5M','10M']},labels={'Budget':'Historical trips','mae_min':'MAE (min)'}))
    with right:
        chart(px.scatter(view,x='elapsed_sec',y='mae_min',color='Model',text='Budget',log_x=True,color_discrete_map=COLORS,
                         labels={'elapsed_sec':'Fit + predict (seconds, log scale)','mae_min':'MAE (min)'}).update_traces(textposition='top center',marker_size=11))
    st.caption('Lower is better. Runtime is for all 1,000 test trips; hosted TabPFN-4 and local LightGBM are not hardware-matched.')
    if not s.empty:
        st.subheader('The long tail benefits most in this sample')
        q=s[(s.model=='tabpfn4') & s.segment.isin(['all trips','route: rare (<100)','route: medium (100–999)','route: common (1k+)','overnight (00–05)','weekend'])]
        impact=[]
        for name,g in q.groupby('segment'):
            g=g.sort_values('train_rows'); first,last=g.iloc[0],g.iloc[-1]
            if first.train_rows==100000 and last.train_rows==10000000 and first.mae_min>0:
                impact.append({'Segment':name.replace('route: ',''),'Reduction':100*(first.mae_min-last.mae_min)/first.mae_min,'Trips':last.n})
        if impact:
            d=pd.DataFrame(impact).sort_values('Reduction')
            chart(px.bar(d,x='Reduction',y='Segment',orientation='h',text=d.Reduction.map(lambda x:f'{x:.1f}%'),hover_data=['Trips'],color_discrete_sequence=['#101075'],labels={'Reduction':'MAE reduction (%)'}).update_traces(textposition='outside',cliponaxis=False),330)
        st.caption('100K → 10M TabPFN-4. Rare routes: 49 test trips; the 95% interval includes zero. Route groups are fixed using historical training counts only. Unseen routes (n=1) omitted.')
        with st.expander('Explore segment accuracy'):
            seg=st.selectbox('Journey group',s.segment.unique(),key='storyseg')
            p=s[s.segment==seg].sort_values('train_rows').assign(Model=lambda x:x.model.map(NAMES),Budget=lambda x:x.train_rows.map(budget))
            chart(px.line(p,x='Budget',y='mae_min',color='Model',markers=True,color_discrete_map=COLORS,labels={'mae_min':'MAE (min)'},hover_data=['n']))
with advisor:
    st.subheader('Find your context budget')
    st.write('Choose the fastest measured configuration that meets your accuracy and runtime limits. No model calls are made.')
    if s.empty:
        st.info('Restore output/segments.csv to use the advisor.')
    else:
        a,b=st.columns(2)
        model=a.selectbox('Model',list(NAMES),format_func=NAMES.get)
        choices=s[s.model==model].segment.unique().tolist()
        segment=b.selectbox('Journey type',choices,index=choices.index('all trips') if 'all trips' in choices else 0)
        c,d=st.columns(2)
        seconds=c.number_input('Maximum benchmark runtime (seconds)',min_value=0.1,value=60.0,step=10.0)
        target=d.number_input('Maximum MAE (minutes)',min_value=0.01,value=3.5,step=0.1)
        feasible,candidates=recommend(m,s,model,segment,seconds,target)
        if feasible.empty:
            st.warning('No tested configuration meets both limits. Try relaxing one of them.')
        else:
            r=feasible.iloc[0]
            st.success(f'Recommended: {budget(r.train_rows)} rows')
            a,b,c=st.columns(3); a.metric('Observed MAE',f'{r.mae_min:.3f} min'); b.metric('Measured runtime',f'{r.elapsed_sec:.2f} s'); c.metric('Segment test trips',str(int(r.n)))
            if r.n<100: st.warning('Small evaluation group: treat this recommendation as exploratory.')
        table=candidates[['train_rows','n','mae_min','elapsed_sec']].copy()
        table['Meets both limits']=(table.mae_min<=target)&(table.elapsed_sec<=seconds)
        st.dataframe(table.rename(columns={'train_rows':'Rows','n':'Test trips','mae_min':'MAE (min)','elapsed_sec':'Runtime (s)'}),hide_index=True)
        st.caption('Retrospective advisor, not a production latency or accuracy guarantee. Runtime always refers to the original full 1,000-trip run, even when a segment is selected.')
with evidence:
    st.subheader('How certain are the gains?')
    if (OUT/'paired_analysis.csv').exists():
        ci=pd.read_csv(OUT/'paired_analysis.csv')
        def label(x):
            model,n=x.rsplit('_',1); return f'{NAMES.get(model,model)} {budget(int(n))}'
        ci['Pair']=ci.baseline.map(label)+' → '+ci.comparison.map(label)
        pairs=ci.Pair.unique().tolist()
        pair=st.selectbox('Paired comparison',pairs,index=min(1,len(pairs)-1))
        p=ci[(ci.Pair==pair)&ci.ci_low.notna()].copy()
        p['plus']=(p.ci_high-p.improvement_min).clip(lower=0); p['minus']=(p.improvement_min-p.ci_low).clip(lower=0)
        f=px.scatter(p,x='improvement_min',y='segment',error_x='plus',error_x_minus='minus',hover_data=['n'],color_discrete_sequence=['#101075'],labels={'improvement_min':'MAE reduction (min)','segment':''}); f.add_vline(x=0,line_dash='dash',line_color='#8993A8')
        chart(f,360)
        st.caption('Paired bootstrap: 10,000 resamples, pointwise 95% intervals. Positive favors the second run. Intervals do not include run-to-run uncertainty or account for correlated trips. Groups of one have no interval.')
    else: st.info('Run python -m src.analyze to generate paired intervals.')
    st.subheader('Full benchmark')
    st.dataframe(m.rename(columns={'model':'Model','train_rows':'Rows','elapsed_sec':'Runtime (s)','n':'Test trips','mae_min':'MAE (min)','median_abs_error_min':'Median (min)','p90_abs_error_min':'P90 (min)','within_5_min_pct':'Within 5 min (%)'}).style.format({'Runtime (s)':'{:.2f}','MAE (min)':'{:.3f}','Median (min)':'{:.3f}','P90 (min)':'{:.3f}','Within 5 min (%)':'{:.1f}'}),hide_index=True)
    st.download_button('Download benchmark CSV',m.to_csv(index=False),'metrics.csv','text/csv')
    with st.expander('Inspect individual predictions'):
        files=sorted(OUT.glob('predictions_*.csv'))
        if files:
            selected=st.selectbox('Run',files,format_func=lambda p:label(p.stem.removeprefix('predictions_')) if (OUT/'paired_analysis.csv').exists() else p.stem)
            p=pd.read_csv(selected)
            f=px.scatter(p,x='duration_min',y='predicted_min',color='route_support',color_continuous_scale=['#C9CDE8','#101075'],opacity=.6,labels={'duration_min':'Actual (min)','predicted_min':'Predicted (min)'})
            end=max(p.duration_min.max(),p.predicted_min.max()); f.add_shape(type='line',x0=0,y0=0,x1=end,y1=end,line=dict(dash='dash',color='#8993A8'))
            chart(f,420); st.dataframe(p.sort_values('abs_error_min',ascending=False).head(30),hide_index=True)
    with st.expander('Method and limitations'):
        st.write('10,888,552 eligible historical trips; the most recent 10M form the context pool. Nested seed-42 samples; identical 1,000 April trips for every run. Inputs: pickup and destination zone, hour, ten-minute bin, weekday and weekend. No final fare, distance or drop-off time as input. MAE uses predictions clipped to 0.01–120 minutes; the prediction scatter displays saved raw predictions. One run per configuration, no production deployment or independent validation of the advisor.')
st.divider()
st.caption('TaxiETA · NYC Taxi & Limousine Commission public trip records · Prior Labs TabPFN-4 · Observational benchmark')
