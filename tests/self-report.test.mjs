import test from 'node:test';
import assert from 'node:assert/strict';
import {parseSelfReportedMetadata} from '../public/self-report.mjs';
const sha='a'.repeat(64);
const make = records => ({source:'consented_self_report',consent_confirmed:true,image_sha256:sha,records});

test('counts supplied labels without forcing unknown records into binary groups', () => {
  const records=[{person_id:'a',gender:'male'},{person_id:'b',gender:'female'},{person_id:'c',gender:'other'},{person_id:'d',gender:'not_provided'}];
  const result=parseSelfReportedMetadata(JSON.stringify(make(records)),sha);
  assert.deepEqual(result.counts,{male:1,female:1,other:1,not_provided:1});
  assert.equal(result.inferred_from_image,false);
  assert.equal(result.verified_by_app,false);
});
test('rejects duplicate records and wrong-image metadata', () => {
  assert.throws(()=>parseSelfReportedMetadata(JSON.stringify(make([{person_id:'a',gender:'male'},{person_id:'a',gender:'male'}])),sha));
  assert.throws(()=>parseSelfReportedMetadata(JSON.stringify(make([])),'b'.repeat(64)));
});
test('does not accept guessed labels or an unrecorded source', () => {
  assert.throws(()=>parseSelfReportedMetadata(JSON.stringify({...make([]),source:'image_guess'}),sha));
  assert.throws(()=>parseSelfReportedMetadata(JSON.stringify({...make([]),consent_confirmed:false}),sha));
  assert.throws(()=>parseSelfReportedMetadata(JSON.stringify(make([{person_id:'a',gender:'looks_female'}])),sha));
});
