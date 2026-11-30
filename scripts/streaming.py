"""CyberShield Stage 07: replay held-out flows through real Spark Structured Streaming.
Run from the project root: python scripts/streaming.py
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / 'outputs' / 'metrics'
LOCAL = ROOT / 'outputs' / 'streaming'


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def hdfs(*args):
    subprocess.run(['hdfs', 'dfs', *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batches', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=1000)
    parser.add_argument('--interval', type=float, default=5)
    args = parser.parse_args()
    if not (1 <= args.batches <= 100 and 1 <= args.batch_size <= 5000 and args.batches * args.batch_size <= 50000 and args.interval >= 0):
        parser.error('Use 1–100 batches, 1–5000 rows per batch, at most 50,000 total rows, and a nonnegative interval.')

    spec = json.loads((METRICS / 'feature_spec.json').read_text())
    summary = json.loads((METRICS / 'evaluation_summary.json').read_text())
    feature_path = spec['hdfs_path']
    model_path = summary['model_path']
    if feature_path != summary['feature_path'] or not all(p.startswith('hdfs://') for p in (feature_path, model_path)):
        raise ValueError('Inconsistent manifest or non-HDFS paths. Check notebooks 05 and 06.')
    base = feature_path.rsplit('/processed/', 1)[0]
    if not feature_path.endswith('/processed/ml_features'):
        raise ValueError(f'Unexpected feature path: {feature_path}')
    os.environ['CYBERSHIELD_HDFS_URI'] = base
    os.chdir(ROOT)
    from cybershield import create_spark_session
    from pyspark.sql import functions as F
    from pyspark.ml import PipelineModel
    from pyspark.ml.functions import vector_to_array
    from pyspark import StorageLevel

    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid4().hex[:8]
    local_run = LOCAL / run_id
    local_run.mkdir(parents=True)
    run_hdfs = f'{base}/streaming/{run_id}'
    inbox, staging = f'{run_hdfs}/input', f'{run_hdfs}/staging'
    checkpoint, predictions = f'{run_hdfs}/checkpoint', f'{run_hdfs}/predictions'
    status = {'run_id': run_id, 'state': 'starting', 'model': summary['champion'],
              'started_at': now(), 'hdfs_run': run_hdfs, 'planned_batches': args.batches,
              'batch_size': args.batch_size, 'interval_seconds': args.interval,
              'sampling': 'Seeded sample of test flows, replayed in completed-flow timestamp order'}

    def set_status(state, **extra):
        status.update(state=state, updated_at=now(), **extra)
        write_json(local_run / 'status.json', status)

    set_status('starting')
    write_json(LOCAL / 'current.json', {'run_id': run_id})
    spark = None
    query = None
    try:
        hdfs('-mkdir', '-p', inbox, staging, predictions)
        spark = create_spark_session()
        spark.conf.set('spark.sql.session.timeZone', 'UTC')
        spark.conf.set('spark.sql.shuffle.partitions', '8')
        spark.sparkContext.setLogLevel('WARN')
        pipeline = PipelineModel.load(model_path)
        cols = ['srcip', 'dstip', 'ltime', 'label'] + spec['traffic_numeric'] + spec['traffic_categorical'] + spec['graph_numeric']
        # Use already enriched test flows. Ground-truth label is retained for audit only;
        # the saved pipeline does not use it as an input feature.
        test = spark.read.parquet(feature_path).filter(F.col('split') == 'test').select(*cols)
        schema = test.schema
        total = args.batches * args.batch_size
        # A bounded seeded sample spans the held-out capture rather than cherry-picking attacks.
        # Only this small demo sample is collected; full dataset remains in HDFS.
        replay = (test.orderBy(F.rand(42)).limit(total)
                  .orderBy('ltime', 'srcip', 'dstip').toJSON().collect())
        if not replay:
            raise RuntimeError('No test flows found.')
        set_status('running', planned_rows=len(replay))
        print(f'Run {run_id}: {len(replay):,} flows; model {summary["champion"]}', flush=True)

        def score_batch(batch, batch_id):
            # foreachBatch provides a static DataFrame, allowing the saved MLlib pipeline
            # (including SQLTransformer) to execute without streaming-specific restrictions.
            start = time.perf_counter()
            scored = (pipeline.transform(batch)
                      .select('srcip', 'dstip', 'ltime', 'proto', 'label', 'prediction',
                              vector_to_array('probability')[1].alias('attack_probability'))
                      .withColumn('batch_id', F.lit(int(batch_id)))
                      .persist(StorageLevel.MEMORY_AND_DISK))
            try:
                # Each input file is bounded; collecting these small prediction batches is safe.
                rows = [r.asDict() for r in scored.collect()]
                if not rows:
                    return
                scored.write.mode('overwrite').parquet(f'{predictions}/batch_{batch_id:05d}')
                elapsed = time.perf_counter() - start
                alerts = sorted((r for r in rows if r['prediction'] == 1.0),
                                key=lambda r: (r['ltime'], r['attack_probability']), reverse=True)
                record = {'batch_id': int(batch_id), 'processed_at': now(), 'rows': len(rows),
                          'flagged': len(alerts), 'actual_attacks': sum(r['label'] == 1.0 for r in rows),
                          'correct': sum(r['label'] == r['prediction'] for r in rows),
                          'min_ltime': min(r['ltime'] for r in rows), 'max_ltime': max(r['ltime'] for r in rows),
                          'seconds': elapsed, 'flows_per_second': len(rows) / max(elapsed, 1e-9),
                          'alerts': alerts[:30]}
                # Atomic replacement ensures Streamlit never sees a half-written file.
                write_json(local_run / f'batch_{batch_id:05d}.json', record)
                print(f'Batch {batch_id}: {len(rows)} flows, {len(alerts)} flagged, {elapsed:.2f}s', flush=True)
            finally:
                scored.unpersist()

        stream = spark.readStream.schema(schema).option('maxFilesPerTrigger', 1).json(inbox)
        query = (stream.writeStream.foreachBatch(score_batch)
                 .option('checkpointLocation', checkpoint)
                 .trigger(processingTime='1 second').start())
        with tempfile.TemporaryDirectory(prefix='cybershield_') as temp:
            for offset in range(0, len(replay), args.batch_size):
                if not query.isActive:
                    raise RuntimeError(f'Stream stopped: {query.exception()}')
                number = offset // args.batch_size
                name = f'flows_{number:05d}.json'
                path = Path(temp) / name
                path.write_text('\n'.join(replay[offset:offset + args.batch_size]) + '\n')
                # Stage then atomically rename on HDFS; Spark only observes complete files.
                hdfs('-put', str(path), f'{staging}/{name}')
                hdfs('-mv', f'{staging}/{name}', f'{inbox}/{name}')
                query.processAllAvailable()
                if offset + args.batch_size < len(replay):
                    time.sleep(args.interval)
        query.processAllAvailable()
        count = sum(json.loads(p.read_text())['rows'] for p in local_run.glob('batch_*.json'))
        if count != len(replay):
            raise RuntimeError(f'Expected {len(replay)} predictions, found {count}.')
        query.stop()
        set_status('completed', processed_rows=count, finished_at=now())
        print(f'MVP_STREAM_COMPLETE: {count} predictions; HDFS: {predictions}', flush=True)
    except KeyboardInterrupt:
        set_status('stopped', finished_at=now())
        print('Replay stopped by user. Completed batch results are retained.', flush=True)
    except Exception as exc:
        set_status('failed', error=str(exc), finished_at=now())
        raise
    finally:
        if query is not None and query.isActive:
            query.stop()
        if spark is not None:
            spark.stop()


if __name__ == '__main__':
    main()
