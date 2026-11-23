/** Sum supplied, consented self-reports. Never classify a person from pixels. */
export function parseSelfReportedMetadata(text, imageSha256) {
  const data = JSON.parse(text);
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error('JSON object-এ source, image_sha256 এবং records থাকতে হবে।');
  if (data.source !== 'consented_self_report' || data.consent_confirmed !== true) {
    throw new Error('শুধু সম্মতিসহ self-reported records গ্রহণ করা হয়। ছবি দেখে guessed labels নয়।');
  }
  if (typeof data.image_sha256 !== 'string' || data.image_sha256.toLowerCase() !== imageSha256) {
    throw new Error('তথ্যের image hash নির্বাচিত ছবির সঙ্গে মেলেনি।');
  }
  if (!Array.isArray(data.records) || data.records.length > 5000) throw new Error('Invalid records list.');
  const counts = {male:0, female:0, other:0, not_provided:0};
  const seen = new Set();
  for (const record of data.records) {
    if (!record || typeof record !== 'object') throw new Error('প্রতিটি record একটি JSON object হতে হবে।');
    if (typeof record.person_id !== 'string' || !record.person_id.trim() || record.person_id.length>128 || seen.has(record.person_id.trim())) {
      throw new Error('প্রতিটি record-এ unique person_id থাকতে হবে।');
    }
    if (!Object.hasOwn(counts, record.gender)) throw new Error('Gender label must be male, female, other or not_provided.');
    seen.add(record.person_id.trim());
    counts[record.gender]++;
  }
  return {source:'user_supplied_consented_self_report', image_sha256:imageSha256, records:data.records.length, counts, verified_by_app:false, inferred_from_image:false};
}
