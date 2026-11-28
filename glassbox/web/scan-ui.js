(() => {
    const scanInput = document.getElementById('scan-text');
    const scanButton = document.getElementById('scan-button');
    const scanStatus = document.getElementById('scan-status');
    const scanResults = document.getElementById('scan-results');
    const scanLevel = document.getElementById('scan-haunt-level');
    const scanCount = document.getElementById('scan-haunt-count');
    const scanMeter = document.getElementById('scan-meter');
    const scanMeterFill = document.getElementById('scan-meter-fill');
    const scanStrip = document.getElementById('scan-surprise-strip');
    const dashboardView = document.getElementById('dashboard-view');
    const scanView = document.getElementById('haunt-scan');
    const sensitivity = document.getElementById('ghost-threshold');
    const navItems = Array.from(document.querySelectorAll('.primary-nav [data-view]'));
    let tokens = null;
    let wasTrimmed = false;

    function activateView(view, updateHash = true) {
        const scanActive = view === 'scan';
        dashboardView.hidden = scanActive;
        scanView.hidden = !scanActive;
        navItems.forEach(item => {
            const active = item.dataset.view === (scanActive ? 'scan' : 'dashboard');
            item.classList.toggle('active', active);
            if (active) item.setAttribute('aria-current', 'page');
            else item.removeAttribute('aria-current');
        });
        if (updateHash) {
            const hash = scanActive ? '#haunt-scan' : '#dashboard';
            if (location.hash !== hash) history.replaceState(null, '', hash);
        }
        window.dispatchEvent(new Event('resize'));
    }

    function tokenTooltip(token) {
        const alternatives = (token.alternatives || [])
            .map(item => `${item.token_str.replace(/\s+/g, ' ') || '∅'} (${(item.probability * 100).toFixed(2)}%)`);
        return [
            `Surprise: ${Number(token.surprise_bits).toFixed(2)} bits`,
            `Raw confidence: ${(Number(token.p_chosen) * 100).toFixed(2)}%`,
            `Entropy: ${Number(token.entropy_bits).toFixed(2)} bits`,
            `Margin: ${(Number(token.margin) * 100).toFixed(2)} percentage points`,
            `Alternatives: ${alternatives.join(', ') || 'none available'}`,
        ].join('\n');
    }

    function renderResults() {
        scanResults.replaceChildren();
        scanStrip.replaceChildren();
        if (!tokens) {
            const empty = document.createElement('div');
            empty.className = 'scan-empty';
            empty.innerHTML = '<svg class="scan-mascot" viewBox="0 0 160 180" aria-hidden="true"><path d="M22 84C22 45 48 18 81 18s58 27 58 66v72l-20-13-19 14-19-14-20 14-19-14-20 13V84Z" fill="#f3ecff"/><ellipse cx="62" cy="79" rx="7" ry="10" fill="#2a1745"/><ellipse cx="101" cy="79" rx="7" ry="10" fill="#2a1745"/><path d="M72 104c5 7 13 7 18 0" fill="none" stroke="#2a1745" stroke-linecap="round" stroke-width="5"/></svg><span>Paste text to summon some ghosts.</span>';
            scanResults.appendChild(empty);
            scanLevel.textContent = 'No scan yet';
            scanCount.textContent = '0 of 0 content tokens';
            scanMeter.setAttribute('aria-valuenow', '0');
            scanMeter.dataset.level = 'idle';
            scanMeterFill.style.width = '0%';
            return;
        }

        const contentTokens = tokens.filter(token => GhostSignals.isCountableToken(token.token_str));
        const ghostCount = contentTokens.filter(token => HauntScan.isGhost(token, sensitivity.value)).length;
        const percent = HauntScan.hauntPercent(tokens, sensitivity.value);
        scanLevel.textContent = `${percent}% haunted`;
        scanCount.textContent = `${ghostCount} of ${contentTokens.length} content tokens`;
        scanMeter.setAttribute('aria-valuenow', String(percent));
        scanMeter.dataset.level = percent < 30 ? 'low' : percent < 60 ? 'medium' : 'high';
        scanMeterFill.style.width = `${percent}%`;

        const maxSurprise = Math.max(1, ...tokens.map(token => Number(token.surprise_bits) || 0));
        tokens.forEach(token => {
            const ghost = HauntScan.isGhost(token, sensitivity.value);
            const chip = document.createElement('span');
            chip.className = `chip chip-gen ${ghost ? 'chip-ghost' : 'chip-solid'}`;
            chip.textContent = vis(token.token_str || '');
            chip.title = tokenTooltip(token);
            chip.setAttribute('aria-label', chip.title);
            chip.tabIndex = 0;
            scanResults.appendChild(chip);

            const bar = document.createElement('span');
            const surprise = Math.max(0, Number(token.surprise_bits) || 0);
            bar.className = `scan-surprise-bar${ghost ? ' is-ghost' : ''}`;
            bar.style.setProperty('--surprise-height', `${Math.max(4, surprise / maxSurprise * 100)}%`);
            bar.title = `${vis(token.token_str)} · ${surprise.toFixed(2)} bits`;
            scanStrip.appendChild(bar);
        });
    }

    async function runScan() {
        const text = scanInput.value;
        if (!text.trim()) {
            tokens = null;
            delete scanStatus.dataset.state;
            scanStatus.textContent = 'Paste some text before scanning.';
            renderResults();
            return;
        }
        tokens = null;
        wasTrimmed = false;
        delete scanStatus.dataset.state;
        scanButton.disabled = true;
        scanStatus.textContent = 'Scanning with one model pass…';
        renderResults();
        try {
            const response = await fetch('/api/scan', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text }),
            });
            const payload = await response.json();
            if (!response.ok) throw new Error(payload.detail || `Scan failed (${response.status}).`);
            if (!Array.isArray(payload.tokens)) throw new Error('Scan returned an invalid response.');
            tokens = payload.tokens;
            wasTrimmed = payload.trimmed;
            renderResults();
            scanStatus.textContent = wasTrimmed
                ? `Text trimmed to the first ${payload.max_tokens} tokens.`
                : `Scanned ${payload.token_count} tokens.`;
        } catch (error) {
            console.error('Haunt Scan failed:', error);
            scanStatus.textContent = error.message || 'Haunt Scan failed. Please try again.';
            scanStatus.dataset.state = 'error';
        } finally {
            scanButton.disabled = false;
        }
    }

    navItems.forEach(item => {
        item.addEventListener('click', event => {
            if (item.dataset.view === 'scan') {
                event.preventDefault();
                activateView('scan');
            } else {
                event.preventDefault();
                activateView('dashboard');
            }
        });
    });
    document.querySelector('[data-open-underhood]').addEventListener('click', () => activateView('dashboard', false));
    scanButton.addEventListener('click', runScan);
    document.querySelectorAll('[data-scan-preset]').forEach(button => {
        button.addEventListener('click', () => {
            scanInput.value = HauntScan.presets[button.dataset.scanPreset];
            runScan();
        });
    });
    sensitivity.addEventListener('input', () => {
        if (tokens) renderResults();
    });
    window.addEventListener('hashchange', () => {
        if (location.hash === '#haunt-scan') activateView('scan', false);
        else if (location.hash === '#dashboard') activateView('dashboard', false);
    });

    if (location.hash === '#haunt-scan') activateView('scan', false);
    else activateView('dashboard', false);
})();
