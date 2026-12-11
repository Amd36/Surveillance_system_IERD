'use strict';
const $ = id => document.getElementById(id);
const cases = { 'known-safe': { known: true, weapon: false, label: 'Known person / no weapon' }, 'known-weapon': { known: true, weapon: true, label: 'Known person / weapon' }, 'unknown-safe': { known: false, weapon: false, label: 'Unknown person / no weapon' }, 'unknown-weapon': { known: false, weapon: true, label: 'Unknown person / weapon' } };
let selected = 'known-safe', generation = 0;
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const show = (id, visible) => $(id).toggleAttribute('hidden', !visible);
let stepCount = 0, encounterComplete = false;
function displayStep(message, number) {
    const li = document.createElement('li'); li.className = 'active'; li.textContent = message;
    if (number) li.dataset.step = number;
    $('step-current').replaceChildren(li);
}
function archiveStep() {
    const previous = $('step-current').firstElementChild;
    if (!previous || !previous.dataset.step) return;
    const from = previous.getBoundingClientRect(), number = previous.dataset.step, message = previous.textContent;
    const item = document.createElement('li'), button = document.createElement('button');
    button.type = 'button'; button.className = 'step-ball'; button.textContent = number; button.disabled = !encounterComplete;
    button.setAttribute('aria-label', `Step ${number}: ${message}`); button.setAttribute('aria-pressed', 'false'); button.title = `Step ${number}: ${message}`;
    button.addEventListener('click', () => {
        if (!encounterComplete) return;
        document.querySelectorAll('.step-ball').forEach(b => b.setAttribute('aria-pressed', String(b === button)));
        displayStep(message); $('current-step-label').textContent = `STEP ${number}`;
    });
    item.append(button); $('step-history').append(item); previous.remove();
    const to = button.getBoundingClientRect();
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) button.animate([
        { transform: `translate(${from.x - to.x}px,${from.y - to.y}px)`, width: `${from.width}px`, height: `${from.height}px`, borderRadius: '5px' },
        { transform: 'translate(0,0)', width: `${to.width}px`, height: `${to.height}px`, borderRadius: '50%' }
    ], { duration: 650, easing: 'cubic-bezier(.4,0,.2,1)' });
}
function step(message) { archiveStep(); displayStep(message, ++stepCount); }
function ready(message) { displayStep(message); }
async function finishEncounter(token) {
    await wait(1200); if (token !== generation) return;
    const message = $('step-current').textContent; encounterComplete = true; archiveStep(); displayStep(message);
    document.querySelectorAll('.step-ball').forEach(button => button.disabled = false);
    $('current-step-label').textContent = 'REVIEW STEPS';
}
function state(title, reason) { $('lock-state').textContent = title; $('reason').textContent = reason; }
function reset() { generation++; stepCount = 0; encounterComplete = false; $('current-step-label').textContent = 'CURRENT STEP'; show('recognition', false); show('caution', false); show('outgoing', false); show('scan-success', false); show('hold-status', false); show('weapon-detection', false); $('hold-progress').value = 0; show('weapon', cases[selected].weapon); $('visitor').setAttribute('class', 'offstage'); $('recognition').setAttribute('class', 'processing'); $('door').classList.remove('open'); document.querySelector('.sim').classList.remove('alert'); $('scene-label').textContent = cases[selected].label; state('CLOSED', 'Ready for arrival.'); $('identity').textContent = 'Waiting'; $('scan').textContent = 'Waiting'; $('sms').textContent = 'Standby'; $('call').textContent = $('call-enabled').checked ? 'Standby' : 'Disabled'; $('run').textContent = 'Run encounter'; $('step-current').replaceChildren(); $('step-history').replaceChildren(); }
document.querySelectorAll('[data-case]').forEach(button => button.addEventListener('click', () => { selected = button.dataset.case; document.querySelectorAll('[data-case]').forEach(b => b.setAttribute('aria-pressed', String(b === button))); reset(); ready('Ready for visitor.'); }));
$('call-enabled').addEventListener('change', () => { reset(); ready('Ready for visitor.'); });
$('run').addEventListener('click', async () => {
    reset(); const token = generation, c = cases[selected], calls = $('call-enabled').checked;
    const pause = async ms => { await wait(ms); return token === generation; };
    $('run').textContent = 'Restart encounter'; if (!await pause(60)) return;
    $('visitor').setAttribute('class', 'arrived'); step('Visitor arrives.'); if (!await pause(1300)) return;
    show('recognition', true); $('face-label').textContent = 'PROCESSING'; $('identity').textContent = 'Processing'; state('VERIFYING', 'Checking identity and scene.'); step('Analyzing face and scene.'); if (!await pause(1500)) return;
    $('recognition').setAttribute('class', c.known ? 'known' : 'unknown'); $('face-label').textContent = c.known ? 'KNOWN' : 'UNKNOWN'; $('identity').textContent = c.known ? 'Person A' : 'Unknown person'; step(c.known ? 'Identity confirmed.' : 'Unknown visitor.'); if (!await pause(1100)) return;
    $('scan').textContent = c.weapon ? 'Weapon detected' : 'Clear';
    if (c.weapon) {
        document.querySelector('.sim').classList.add('alert'); show('caution', true); show('weapon-detection', true); state('CLOSED · ALERT', 'Weapon detected. Access blocked.'); step('Weapon detected. Door locked.'); if (!await pause(1100)) return;
        show('outgoing', true); $('outgoing-sms').textContent = 'SMS → Registered contact'; $('outgoing-call').textContent = 'Call waiting'; $('sms').textContent = 'Sending'; step('Sending SMS to registered contact.'); if (!await pause(1500)) return;
        $('sms').textContent = 'Submitted'; $('outgoing-sms').textContent = 'SMS submitted';
        if (calls) { $('call').textContent = 'Dialing'; $('outgoing-call').textContent = 'Outgoing call → Registered contact'; step('Calling registered contact.'); } else { $('outgoing-call').textContent = 'Call disabled'; step('SMS alert submitted.'); } if (!await pause(1800)) return;
        $('visitor').setAttribute('class', 'departed'); show('recognition', false); step('Visitor leaves. Lock stays closed.'); if (!await pause(1200)) return; show('caution', false); show('weapon-detection', false); show('hold-status', true);
        for (let seconds = 5; seconds > 0; seconds--) { state('CLOSED · HOLD', `Security hold: ${seconds} s.`); if (!await pause(1000)) return; $('hold-progress').value = 6 - seconds; }
        if (calls) { $('call').textContent = 'Ended'; $('outgoing-call').textContent = 'Call ended'; } state('CLOSED', 'New authorization required.'); step('Hold complete. Door secured.');
    } else if (c.known) {
        $('scan').textContent = 'Scanning'; state('VERIFYING', 'Checking for weapons.'); step('Checking for weapons.'); if (!await pause(1400)) return;
        $('scan').textContent = 'No weapon detected'; show('scan-success', true); step('No weapon detected.'); if (!await pause(1300)) return;
        $('door').classList.add('open'); state('OPEN', 'Access granted.'); step('Access granted. Door opens.'); if (!await pause(1100)) return;
        show('recognition', false); $('visitor').setAttribute('class', 'passing'); step('Visitor passes through.'); if (!await pause(2800)) return;
        $('visitor').setAttribute('class', 'inside'); if (!await pause(1100)) return; $('door').classList.remove('open'); state('CLOSED', 'Access window complete.'); step('Door closed and secured.');
    } else { state('CLOSED', 'Unknown identity. Access denied.'); step('Access denied. Door stays closed.'); if (!await pause(1800)) return; show('recognition', false); $('visitor').setAttribute('class', 'departed'); step('Visitor leaves. Door secured.'); }
    await finishEncounter(token);
});
reset(); ready('Choose a visitor to begin.');
