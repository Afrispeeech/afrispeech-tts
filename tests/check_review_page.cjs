// Exercise the exported page's real script, including downloaded decisions.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const page = fs.readFileSync(process.argv[2], 'utf8');
const script = page.match(/<script>([\s\S]*)<\/script>/)[1];
const count = [...page.matchAll(/<article data-index="/g)].length;
const expectedCount = Number(process.argv[3] || 90);
for (const storageAllowed of [true, false]) {
  const fields = ['recording_usable', 'transcript_correct', 'tone_correct', 'corrected_transcript', 'notes'];
  function control(field = '') {
    return {dataset: {field}, value: '', tagName: fields.slice(0, 3).includes(field) ? 'SELECT' : 'TEXTAREA', events: {}, addEventListener(name, fn) {this.events[name] = fn;}, focus() {}};
  }
  const controls = Array.from({length: count}, () => fields.map(control));
  const status = {}, reviewer = control(), button = control();
  let downloaded, clicked = false;
  const context = {Blob, setTimeout: fn => fn(), URL: {createObjectURL(blob) {downloaded = blob; return 'blob:test';}, revokeObjectURL() {}}, localStorage: {getItem() {if (!storageAllowed) throw Error('disabled'); return null;}, setItem() {if (!storageAllowed) throw Error('disabled');}}, document: {
    getElementById(id) {return {status, reviewer, download: button}[id];},
    querySelectorAll() {return controls.map((list, i) => ({dataset: {index: String(i)}, querySelectorAll() {return list;}}));},
    createElement() {return {click() {clicked = true;}};}
  }};
  vm.createContext(context);
  vm.runInContext(script, context);
  assert.equal(count, expectedCount);
  assert.ok(status.textContent.startsWith('0 / ' + count));
  button.events.click();
  assert.equal(clicked, false, 'Unnamed reviewer must not export judgments');
  reviewer.value = 'test-reviewer';
  controls[0][0].value = 'true'; controls[0][0].events.change();
  controls[0][1].value = 'false'; controls[0][1].events.change();
  controls[0][2].value = 'unsure'; controls[0][2].events.change();
  controls[0][3].value = 'ọ̀ owó'; controls[0][3].events.change();
  button.events.click();
  assert.equal(clicked, true);
  downloaded.text().then(text => {
    const rows = text.trim().split('\n').map(JSON.parse);
    assert.equal(rows.length, expectedCount);
    assert.equal(rows[0].recording_usable, true);
    assert.equal(rows[0].transcript_correct, false);
    assert.equal(rows[0].tone_correct, 'unsure');
    assert.equal(rows[0].corrected_transcript, 'ọ̀ owó');
    assert.equal(rows[0].review_status, 'review_recorded');
    assert.equal(rows[0].reviewer_id, 'test-reviewer');
    if (rows.length > 1) {
      assert.equal(rows[1].review_status, 'not_reviewed');
      assert.equal(rows[1].tone_correct, null);
      assert.equal(rows[1].reviewer_id, null);
    }
    console.log('PASS: review download, Unicode, unset judgments, storage ' + (storageAllowed ? 'enabled' : 'disabled'));
  });
}
