"""Record the author's existing metric prediction without a second forward."""
from pathlib import Path
import json
import numpy as np

def install(tree,output):
    output=Path(output);original_add=tree.add_metrics
    def add_metrics(x_train,y_train,x_val,y_val):
        original_add(x_train,y_train,x_val,y_val)
        metric=tree.callbacks[-1];original_epoch=metric.on_epoch_end
        best=-float('inf')
        def epoch_end(epoch,logs=None):
            nonlocal best
            predictions=[];predict=metric.model.predict
            def captured(x,*args,**kwargs):
                if x is not x_val:raise ValueError('Unexpected author metric prediction input')
                result=predict(x,*args,**kwargs)
                predictions.append(np.asarray(result).reshape(-1).copy())
                return result
            metric.model.predict=captured
            try:original_epoch(epoch,logs)
            finally:metric.model.predict=predict
            if len(predictions)!=1:raise ValueError('Expected exactly one author metric prediction')
            if logs is None or 'val_auc' not in logs:raise ValueError('Author metric missing')
            output.mkdir(parents=True,exist_ok=True)
            clean={name:float(value) for name,value in logs.items() if isinstance(value,(float,int,np.number))}
            with (output/'author_epoch_history.jsonl').open('a') as f:
                f.write(json.dumps(dict(epoch=epoch+1,**clean))+'\n')
            score=predictions[0];ids=np.asarray(x_val).reshape(-1)
            labels=np.asarray(y_val).reshape(-1)
            if score.shape!=ids.shape or labels.shape!=ids.shape:raise ValueError('Validation axis')
            if float(logs['val_auc'])>best:
                best=float(logs['val_auc']);output.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(output/'selected_validation_predictions.npz',node_id=ids,label=labels,score=score)
                (output/'selected_validation.json').write_text(json.dumps(dict(epoch=epoch+1,val_auc=best,
                    source='original_KGCNMetric_single_forward',additional_prediction_calls=0))+'\n')
        metric.on_epoch_end=epoch_end
    tree.add_metrics=add_metrics

