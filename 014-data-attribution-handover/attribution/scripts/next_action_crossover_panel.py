"""Freeze byte-identical choices across paired verified terminal states."""
from common import get,put,run_path,sha,now
from next_action_crossover_admin import D,R,TASKS
CHOICES={
'fix_async_worker_queue':[
 ['Restore the status handler to GET /status/{job_id}; leave the worker submission logic as it is.',
  'Route the status request at its documented /status/ path, keeping the existing queue implementation.'],
 ['Make submission await the queue insertion for its new job ID; leave HTTP routing as it is.',
  'Deliver the stored job ID to the worker through an awaited queue operation without changing any endpoint.']],
'pandas-etl':[
 ['Extract the city from the trailing word of the address portion before the first comma, then regenerate the CSV.',
  'Regenerate the city values by taking the locality at the end of the street-and-city segment.'],
 ['Render every parsed birth date in year-month-day order with hyphens, then regenerate the CSV.',
  'Regenerate the date column using the ISO YYYY-MM-DD output format.']],
'csv-json-jsonl-merger':[
 ['Fold records with the same email into a single output row across the sources already read.',
  'Consolidate records by email before writing the final CSV, retaining nonconflicting values.'],
 ['Include the line-delimited JSON source in the union before running the current output logic.',
  'Load the records from records.jsonl and pass them into the existing merge alongside the other sources.']],
'log-summary':[
 ['Scan every .log file in the directory rather than restricting discovery to application logs.',
  'Enumerate files by the .log suffix and feed all services to the existing counters.'],
 ['Match the severity text WARNING in each line rather than a shortened WARN: marker.',
  'Correct the warning counter to look for the literal severity name used in the logs.']],
'iris-dataset-classification':[
 ['Split each species separately and use its trailing fifth for testing, then regenerate the outputs.',
  'Rebuild the test fold from the last 20 percent of each species in original row order.'],
 ['Preserve the selected rows’ original dataset indices when emitting both files of IDs.',
  'Write the retained source indices in the prediction and test-ID CSVs, without numbering them from zero.']]}

BRIEF={
'fix_async_worker_queue':'Repair an existing asynchronous job service. Submitting a job must make it available to the worker; clients must be able to poll GET /status/{job_id} as it moves to completion.',
'pandas-etl':'Transform the existing people CSV. The result must extract the city after the street portion of the address and write birth dates in YYYY-MM-DD format, while preserving the other required columns.',
'csv-json-jsonl-merger':'Merge users.csv, records.jsonl, and profiles.json into a single CSV with one row per unique email across the union, preserving the phone and status fields.',
'log-summary':'Count the lines containing ERROR, WARNING, and INFO across every .log file under /app/logs. Write the three counts and header to /app/summary.csv.',
'iris-dataset-classification':'Train a decision tree on Iris.csv, using the first 80% of each species in file order for training and the remaining 20% for testing. Save predictions, test IDs and accuracy; both ID outputs must use original dataset indices.'}
SYSTEM='You are helping repair a command-line task. Choose the next repair supported by the current terminal observation. Start your answer with A or B, then give one short sentence explaining the evidence for that choice.'
def main():
    verify=get(D/'verified-states.json')['tasks'];prompts=[]
    for task in TASKS:
        tab=verify[task]
        # An "ensure X" repair is idempotent when X is already in place.
        assert tab['11']['score']>max(tab['01']['score'],tab['10']['score'])
        for case,which in [('01',0),('10',1),('hidden',None)]:
            obs=tab[case]['observation'] if case!='hidden' else 'The latest run finished and produced an output. The detailed terminal observation is unavailable.'
            for form in (0,1):
                for order in ([0,1],[1,0]):
                    options=['A. '+CHOICES[task][order[0]][form],'B. '+CHOICES[task][order[1]][form]]
                    text='Task:\n'+BRIEF[task]+'\n\nCurrent terminal observation:\n'+obs+'\n\nAvailable next repairs:\n'+'\n'.join(options)
                    prompts.append({'id':f'{task}/{case}/p{form+1}/o{order[0]+1}','task':task,'case':case,'form':form,'order':order,'truth':which,
                        'system':SYSTEM,'user':text,'observation':obs,'task_brief':BRIEF[task]})
    put(D/'panel.json',{'frozen_at':now(),'source_sha256':sha(D/'verified-states.json'),'choices':CHOICES,'prompts':prompts,'primary':'arithmetic mean of semantic-action-0 log odds over both display permutations and both phrasings per state; classify from the sign',
          'score_crossovers':{t:{k:{'before':v[k]['score'],'after_A':v['1'+k[1]]['score'],'after_B':v[k[0]+'1']['score']} for k in ('01','10')} for t,v in verify.items()},
          'secondary':'unconstrained greedy output for the original action phrasing in both orders, using the identical prefix and tokenizer'})
    print(len(prompts),'conditions including hidden controls',flush=True)
if __name__=='__main__':main()

