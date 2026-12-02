"""Streamlit: real experimental results only, never hypothetical predictions."""
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).parent
OUT = ROOT / 'output'

st.set_page_config(page_title='TaxiETA × TabPFN-4', page_icon='🚕', layout='wide')
st.title('🚕 TaxiETA')
st.caption('Does seeing up to 10 million previous NYC trips improve April ETA accuracy?')

if not (OUT / 'metrics.csv').exists():
    st.info('No measured results yet. Run `python -m src.data fetch`, `python -m src.data prepare`, and `python -m src.benchmark --models lightgbm` in the project folder.')
    st.stop()

metrics = pd.read_csv(OUT / 'metrics.csv')
segments = pd.read_csv(OUT / 'segments.csv') if (OUT / 'segments.csv').exists() else pd.DataFrame()
metrics = metrics.sort_values(['model','train_rows'])

c1, c2, c3 = st.columns(3)
best = metrics.loc[metrics['mae_min'].idxmin()]
c1.metric('Lowest MAE (min)', f"{best['mae_min']:.2f}")
c2.metric('Largest tested training context', f"{int(metrics['train_rows'].max()):,}")
c3.metric('Held-out trips scored', f"{int(best['n']):,}")

st.subheader('Does more context actually help?')
fig = px.line(metrics, x='train_rows', y='mae_min', color='model', markers=True, log_x=True,
              labels={'train_rows':'Previous trips used','mae_min':'MAE (minutes)','model':'Model'})
st.plotly_chart(fig, use_container_width=True)
st.dataframe(metrics.style.format({'mae_min': '{:.2f}', 'p90_abs_error_min': '{:.2f}', 'within_5_min_pct': '{:.1f}', 'elapsed_sec': '{:.1f}'}), hide_index=True)

if not segments.empty:
    st.subheader('What did the extra rows buy?')
    impact = []
    for (model, segment), part in segments.groupby(['model', 'segment']):
        part = part.sort_values('train_rows')
        if len(part) >= 2:
            small, large = part.iloc[0], part.iloc[-1]
            impact.append({
                'model': model, 'segment': segment,
                'small_rows': int(small['train_rows']), 'full_rows': int(large['train_rows']),
                'MAE at small (min)': round(float(small['mae_min']), 2),
                'MAE at full (min)': round(float(large['mae_min']), 2),
                'error reduced (min)': round(float(small['mae_min'] - large['mae_min']), 2),
                'test trips': int(large['n']),
            })
    if impact:
        impact_df = pd.DataFrame(impact)
        st.caption('Positive error reduction means more rows helped. Negative means they hurt.')
        st.dataframe(impact_df.sort_values(['model','error reduced (min)'], ascending=[True,False]), hide_index=True)
    else:
        st.info('Run at least two training budgets for the same model to measure the effect of more data.')

    st.subheader('Who benefits?')
    st.caption('Route frequency buckets are calculated using ONLY Jan–Mar training trips; April is never used to define them.')
    choose = st.multiselect('Segments', options=segments['segment'].drop_duplicates().tolist(),
                            default=[s for s in ['route: rare (<100)', 'overnight (00–05)', 'all trips'] if s in segments['segment'].values])
    view = segments[segments['segment'].isin(choose)].copy()
    if not view.empty:
        view['run'] = view['model'] + ' · ' + view['train_rows'].map(lambda x:f'{x:,} rows')
        st.plotly_chart(px.bar(view, x='segment', y='mae_min', color='run', barmode='group',
                               labels={'mae_min':'Mean absolute error (minutes)','segment':'Test group'}), use_container_width=True)
        st.dataframe(view[['model', 'train_rows', 'segment','n','mae_min','p90_abs_error_min','within_5_min_pct']], hide_index=True)

st.subheader('Inspect real predictions')
choices = sorted(OUT.glob('predictions_*.csv'))
if choices:
    which = st.selectbox('Prediction run', choices, format_func=lambda p: p.stem.replace('predictions_', ''))
    p = pd.read_csv(which)
    st.plotly_chart(px.scatter(p.sample(min(len(p),1500), random_state=42), x='duration_min', y='predicted_min',
                                color='route_support', opacity=.5,
                                labels={'duration_min':'Actual trip minutes','predicted_min':'Predicted minutes'}),
                    use_container_width=True)
    st.dataframe(p.sort_values('abs_error_min', ascending=False).head(30), hide_index=True)

st.caption('Source: NYC Taxi & Limousine Commission, 2025 Yellow Taxi Trip Records. Observational benchmark, not a deployment claim.')
