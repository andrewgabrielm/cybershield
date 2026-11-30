"""CyberShield Stage 08 dashboard. Run: streamlit run dashboard/app.py"""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / 'outputs' / 'metrics'
FIGURES = ROOT / 'outputs' / 'figures'
STREAM = ROOT / 'outputs' / 'streaming'
st.set_page_config(page_title='CyberShield', page_icon='🛡️', layout='wide')
st.title('CyberShield | Network Intrusion Detection')
st.caption('Hadoop HDFS · Spark SQL · GraphX · Spark MLlib · Structured Streaming')
st.info('Simulated real-time detection of completed historical network flows (UNSW-NB15). Not live packet capture or production monitoring.')


def read_json(path):
    return json.loads(path.read_text())


def figure(name, caption):
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.caption(f'Figure unavailable: {name}')


live, evaluation, graph = st.tabs(['Streaming monitor', 'Model evaluation', 'GraphX analytics'])

with live:
    @st.fragment(run_every='2s')
    def monitor():
        pointer = STREAM / 'current.json'
        if not pointer.exists():
            st.warning('No replay started. Run `python scripts/streaming.py` in another terminal.')
            return
        run = STREAM / read_json(pointer)['run_id']
        status = read_json(run / 'status.json')
        st.write(f'**Replay status:** {status["state"].upper()} | **Model:** {status["model"]}')
        st.caption(f'Run: {status["run_id"]} · Last status update: {status["updated_at"]}')
        if status['state'] == 'failed':
            st.error(status.get('error', 'Streaming failed. Check terminal.'))
        batches = [read_json(p) for p in sorted(run.glob('batch_*.json'))]
        if not batches:
            st.write('Waiting for the first completed micro-batch…')
            return
        b = pd.DataFrame([{k: v for k, v in r.items() if k != 'alerts'} for r in batches]).sort_values('batch_id')
        processed, flagged = int(b.rows.sum()), int(b.flagged.sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Flows processed', f'{processed:,}')
        c2.metric('Predicted attacks', f'{flagged:,}')
        c3.metric('Predicted normal', f'{processed - flagged:,}')
        c4.metric('Flagged rate', f'{flagged/processed:.1%}')
        if status.get('planned_rows'):
            st.progress(min(1.0, processed / status['planned_rows']), text=f'{processed:,} / {status["planned_rows"]:,} replay flows')
        a, c = st.columns(2)
        with a:
            st.subheader('Traffic per micro-batch')
            st.line_chart(b.set_index('batch_id')[['rows', 'flagged', 'actual_attacks']].rename(columns={'rows':'Total flows', 'flagged':'Predicted attacks', 'actual_attacks':'Actual attacks (replay labels)'}))
        with c:
            st.subheader('Processing throughput')
            st.line_chart(b.set_index('batch_id')['flows_per_second'])
            st.caption('Flows/s includes inference and HDFS prediction write; excludes replay pause and trigger wait.')
        st.subheader('Recent predicted intrusion alerts')
        alerts = [a for batch in reversed(batches) for a in batch['alerts']][:30]
        if alerts:
            df = pd.DataFrame(alerts)
            df['Completed flow (UTC)'] = pd.to_datetime(df['ltime'], unit='s', utc=True)
            df['Attack probability'] = df['attack_probability'].map(lambda x: f'{x:.1%}')
            st.dataframe(df[['Completed flow (UTC)', 'srcip', 'dstip', 'proto', 'Attack probability']].rename(columns={'srcip':'Source IP','dstip':'Destination IP','proto':'Protocol'}), hide_index=True, use_container_width=True)
        else:
            st.write('No attacks predicted in completed batches yet.')
        st.caption('Replay labels are used only to audit predictions, never to make them. Alerts are model predictions, not confirmed intrusions.')
        st.write(f'**Replay accuracy:** {b.correct.sum()/processed:.2%} (on the replay sample)')
        with st.expander('Micro-batch details and HDFS output'):
            st.code(status['hdfs_run'] + '/predictions')
            st.dataframe(b.drop(columns=['min_ltime','max_ltime']), hide_index=True)
    monitor()

with evaluation:
    summary_path = METRICS / 'evaluation_summary.json'
    if summary_path.exists():
        summary = read_json(summary_path)
        m = summary['champion_test_metrics']
        st.subheader('Held-out chronological test results')
        st.caption(f'Validation-selected model: {summary["champion"]} | Test flows: {int(m["rows"]):,}')
        c1, c2, c3, c4 = st.columns(4)
        for col, title, key in zip([c1,c2,c3,c4], ['Accuracy','Precision','Recall','F1'], ['accuracy','precision','recall','f1']):
            col.metric(title, f'{m[key]:.2%}')
        st.write(f'**PR-AUC:** {m["pr_auc"]:.4f} · **ROC-AUC:** {m["roc_auc"]:.4f}')
        test_path = METRICS / 'test_metrics.csv'
        if test_path.exists():
            df = pd.read_csv(test_path)
            st.dataframe(df[['experiment','accuracy','precision','recall','f1','pr_auc','roc_auc']].round(4), hide_index=True)
            st.bar_chart(df.set_index('experiment')[['precision','recall','f1','pr_auc']])
        ablation = METRICS / 'graph_ablation.csv'
        if ablation.exists():
            d = pd.read_csv(ablation).iloc[0]
            st.write(f'**GraphX ablation:** F1 change {d["delta_f1"]*100:+.2f} percentage points; recall change {d["delta_recall"]*100:+.2f} percentage points.')
        figure('test_confusion_matrices.png', 'Confusion matrix for the selected model')
        benchmarks = METRICS / 'mvp_benchmarks.csv'
        if benchmarks.exists():
            st.subheader('Local performance benchmark')
            st.dataframe(pd.read_csv(benchmarks).round(2), hide_index=True)
        st.caption('Results are from the same short laboratory capture; they do not establish generalization to new networks or multi-node scalability.')
    else:
        st.warning('Run notebook 06 to generate evaluation artifacts.')

with graph:
    st.subheader('Historical IP communication graph')
    st.write('GraphX calculated host PageRank, degree and flow counts using January traffic. Those fixed features were joined to February completed flows before model training and replay.')
    a, b = st.columns([3,2])
    with a:
        figure('historical_graph.png', 'Historical directed communication network (busiest edges)')
    with b:
        figure('historical_pagerank.png', 'Most central hosts by GraphX PageRank')
    path = METRICS / 'graph' / 'historical_host_features.csv'
    if path.exists():
        hosts = pd.read_csv(path).sort_values('pagerank', ascending=False)
        st.dataframe(hosts.head(10), hide_index=True)
    st.caption('Network centrality is not by itself an indicator of malicious activity.')
