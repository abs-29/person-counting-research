/** Paired browser check on 32 predefined difficult validation examples.
 * Requires local preview 4173 and the existing private local dataset.
 * This diagnostic subset is not a final or representative accuracy benchmark.
 */
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
const {chromium}=require(process.env.PLAYWRIGHT_PATH || 'playwright');
(async()=>{
  const root=path.resolve(__dirname,'..');
  const research=process.env.PERSON_COUNTING_RESEARCH || path.resolve(root,'../Person_Counting_Research');
  const rows=JSON.parse(fs.readFileSync(path.join(research,'results/experiments/detail_crop_pilot_v3/predictions.json'),'utf8'));
  const cohort=['zero','small','crowded','other_positive'].flatMap(g=>rows.filter(r=>r.cohort===g).slice(0,8));
  assert.equal(cohort.length,32);
  const metadata=JSON.parse(fs.readFileSync(path.join(root,'public/model.json'),'utf8'));
  const browser=await chromium.launch({headless:true,...(process.env.CHROME_PATH?{executablePath:process.env.CHROME_PATH}:{})});
  const all=[];const errors=[];let posts=0;
  try{
    for(const mode of ['single_scale','multiscale_detail']){
      const page=await browser.newPage();
      page.on('pageerror',e=>errors.push(e.message));
      page.on('request',r=>{if(r.method()==='POST')posts++;});
      const profile={...metadata,inference_mode:mode,fusion:mode==='single_scale'?null:metadata.fusion};
      await page.route('**/*',route=>{
        const url=new URL(route.request().url());
        if(!['127.0.0.1','localhost'].includes(url.hostname))return route.abort();
        if(url.pathname==='/model.json')return route.fulfill({status:200,contentType:'application/json',body:JSON.stringify(profile)});
        return route.continue();
      });
      await page.goto('http://127.0.0.1:4173',{waitUntil:'networkidle'});
      const results=[];
      for(let i=0;i<cohort.length;i++){
        const row=cohort[i];
        if(i>0)await page.locator('#clear').click();
        const name=`coco_${String(row.coco_id).padStart(12,'0')}.jpg`;
        await page.locator('#image-input').setInputFiles(path.join(research,'data_yolo/images/validation',name));
        await page.waitForFunction(()=>!document.getElementById('run').disabled);
        await page.locator('#run').click();
        await page.waitForFunction(()=>document.getElementById('result-badge').textContent==='সম্পন্ন',null,{timeout:180000});
        const count=Number(await page.locator('#count').textContent());
        results.push({coco_id:row.coco_id,cohort:row.cohort,ground_truth:row.ground_truth,predicted_count:count});
        if((i+1)%8===0)console.log(JSON.stringify({mode,completed:i+1,total:32}));
      }
      const differences=results.map(r=>r.predicted_count-r.ground_truth);
      all.push({mode,images:32,exact_match_accuracy:differences.filter(e=>e===0).length/32,mae:differences.reduce((s,e)=>s+Math.abs(e),0)/32,rmse:Math.sqrt(differences.reduce((s,e)=>s+e*e,0)/32),results});
      await page.close();
    }
    assert.equal(posts,0);assert.deepEqual(errors,[]);
    const proof={status:'COMPLETED',scope:'Fixed 32-image stratified difficult validation diagnostic; not a representative full test or gender benchmark',cohort_selection:'first 8 in each pre-existing 32-image pilot group, not selected by new prediction success',photo_post_requests:posts,page_errors:errors,models:all};
    fs.writeFileSync(path.join(root,'tmp/browser-detail-evaluation.json'),JSON.stringify(proof,null,2));
    console.log(JSON.stringify({status:proof.status,models:all.map(({results,...metrics})=>metrics)},null,2));
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
