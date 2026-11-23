/** Verify Python-to-JavaScript merge parity on saved real detections. */
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
(async()=>{
  const {mergeDetailDetections}=await import('../public/detector.mjs');
  const root=path.resolve(__dirname,'..');
  const fixture=JSON.parse(fs.readFileSync(process.argv[2] || path.join(root,'tmp/fusion-parity.json'),'utf8'));
  for(const row of fixture.images){
    const actual=mergeDetailDetections(row.base,row.detail,row.width,row.height,fixture.policy);
    assert.equal(actual.length,row.expected_count,`COCO ${row.coco_id}: browser merge differs from recorded Python policy`);
  }
  const proof={status:'PASS',images:fixture.images.length,merge_count_matches_python_for_all_images:true,scope:'Cross-language merge parity on saved real validation detections, not a browser accuracy benchmark'};
  fs.writeFileSync(path.join(root,'verification/fusion-parity.json'),JSON.stringify(proof,null,2));
  console.log(JSON.stringify(proof,null,2));
})().catch(e=>{console.error(e);process.exitCode=1;});
