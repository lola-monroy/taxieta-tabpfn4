"""Recommend a measured budget, not a latency or accuracy guarantee."""
def recommend(metrics, segments, model, segment, max_seconds, max_mae):
    data = segments[(segments.model == model) & (segments.segment == segment)].merge(metrics[['model','train_rows','elapsed_sec']], on=['model','train_rows'], validate='one_to_one')
    feasible = data[(data.elapsed_sec <= max_seconds) & (data.mae_min <= max_mae)]
    return feasible.sort_values(['elapsed_sec','mae_min','train_rows']), data.sort_values('train_rows')
