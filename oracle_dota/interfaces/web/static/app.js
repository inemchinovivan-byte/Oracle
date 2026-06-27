const $ = (id) => document.getElementById(id);
    const INFORMATIONAL_CRITERIA = new Set(["experience", "draft_completeness", "lane_data"]);
    const CATEGORY_BY_KEY = {
      team_strength: "team",
      recent_form: "team",
      momentum: "team",
      side: "team",
      closing_speed: "team",
      head_to_head: "team",
      market_odds: "team",
      draft_teamfight: "draft",
      draft_control: "draft",
      draft_tempo: "draft",
      draft_scaling: "draft",
      draft_objectives: "draft",
      draft_save_sustain: "draft",
      draft_high_ground: "draft",
      draft_counters: "draft",
      hero_stats_winrate: "draft",
      hero_stats_pairs: "draft",
      hero_stats_matchups: "draft",
      player_hero_comfort: "player",
      roster_stability: "player"
    };
    let selectedMatchId = null;
    let selectedLineups = null;
    let selectedMatchMeta = null;
    let activeTab = "all";
    let lastPrediction = null;
    let externalContexts = [];
    let sourceCatalog = [];
    let lastDatabaseStatus = null;

    function setStatus(text) { $("status").textContent = text; }
    function pct(value) { return `${(value * 100).toFixed(1)}%`; }
    function pct100(value) { return `${Number(value || 0).toFixed(1)}%`; }
    function num(value) { return Number(value || 0).toFixed(2); }
    function when(ts) {
      if (!ts) return "время неизвестно";
      return new Date(ts * 1000).toLocaleString("ru-RU", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
    }
    function statusLabel(status) {
      if (status === "live") return "live";
      if (status === "soon") return "скоро";
      return "недавний";
    }
    function groupLabel(status) {
      if (status === "live") return "Идут сейчас";
      if (status === "soon") return "Скоро";
      return "Недавние";
    }
    function sourceStatusLabel(status) {
      const labels = {
        not_configured: "не настроен",
        connected: "подключен",
        error: "ошибка",
        rate_limited: "лимит",
        unavailable: "недоступен",
        partial: "частично",
        no_key_required: "без ключа",
        connected_but_limited: "частично"
      };
      return labels[status] || status || "не проверен";
    }

    function setupPageLayout() {
      const dataMount = $("dataPageMount");
      const techMount = $("techPageMount");
      document.querySelectorAll(".data-tools").forEach((node) => dataMount.appendChild(node));
      document.querySelectorAll(".ai-tools, .context-tools, .display-tools, .technical-block, .debug-json").forEach((node) => techMount.appendChild(node));
      document.querySelectorAll("[data-page-target]").forEach((button) => {
        button.addEventListener("click", () => switchPage(button.dataset.pageTarget));
      });
      $("refreshChecklist").addEventListener("click", () => {
        renderChecklist(lastDatabaseStatus);
        loadDatabaseStatus();
      });
    }

    function switchPage(pageId) {
      document.querySelectorAll(".app-page").forEach((page) => page.classList.toggle("hidden", page.id !== pageId));
      document.querySelectorAll("[data-page-target]").forEach((button) => button.classList.toggle("active", button.dataset.pageTarget === pageId));
      if (pageId === "checklistPage") renderChecklist(lastDatabaseStatus);
    }

    async function loadMatches() {
      setStatus("Загружаю матчи...");
      $("matches").innerHTML = `<div class="empty">Загрузка...</div>`;
      try {
        const response = await fetch(`/api/matches?limit=${encodeURIComponent($("matchLimit").value)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось загрузить матчи");
        renderMatches(data.matches || []);
        setStatus("Матчи загружены");
      } catch (error) {
        $("matches").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
        setStatus("Ошибка загрузки матчей");
      }
    }

    async function loadDatabaseStatus() {
      try {
        const response = await fetch("/api/database-status");
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось получить статус базы");
        renderDatabaseStatus(data);
      } catch (error) {
        $("databaseStatus").textContent = `Ошибка статуса базы: ${error.message}`;
      }
    }

    async function updateDatabase() {
      $("databaseStatus").textContent = "Обновляю базу pro-матчей...";
      try {
        const response = await fetch("/api/update-database", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ source_settings: sourceSettings() }) });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось обновить базу");
        renderDatabaseStatus(data.status || data);
      } catch (error) {
        $("databaseStatus").textContent = `Обновление не выполнено: ${error.message}`;
      }
    }

    function renderDatabaseStatus(data) {
      lastDatabaseStatus = data || {};
      const warnings = (data.warnings || []).join(" ");
      const connected = (data.connected_sources || []).join(", ") || "нет";
      const missing = (data.not_configured_sources || []).join(", ") || "нет";
      const sourceRows = (data.source_statuses || []).map((source) => `${source.name}: ${source.configured ? "подключен" : "не настроен"}${source.missing_capabilities?.length ? " · нет: " + source.missing_capabilities.join(", ") : ""}`);
      const healthRows = (data.source_health || []).map((source) => `${source.source_id}: ${sourceStatusLabel(source.status)}${source.capabilities_missing?.length ? " · не хватает: " + source.capabilities_missing.join(", ") : ""}${source.error_message_ru ? " · " + source.error_message_ru : ""}`);
      const readiness = data.connection_readiness || {};
      $("databaseStatus").innerHTML = `
        <div>Всего: <strong>${data.total_matches || 0}</strong> · пригодно: <strong>${data.eligible_for_training || 0}</strong> · исключено: <strong>${data.excluded_from_training || 0}</strong></div>
        <div>Цель: минимум ${data.target_min_matches || 10000}, оптимум ${data.target_ideal_matches || 25000}+</div>
        <div>Подключены: ${escapeHtml(connected)}</div>
        <div>Не настроены: ${escapeHtml(missing)}</div>
        <div>Готовность: ${escapeHtml(readiness.connection_readiness || "нет аудита")} · ${escapeHtml(data.next_recommended_action || "")}</div>
        <div>${escapeHtml(warnings || "База ожидает загрузки источников.")}</div>
      `;
      $("sourceStatus").innerHTML = healthRows.length ? healthRows.map((row) => `<div>${escapeHtml(row)}</div>`).join("") : sourceRows.length ? sourceRows.map((row) => `<div>${escapeHtml(row)}</div>`).join("") : "Нет статусов источников.";
      renderChecklist(data);
    }

    function renderChecklist(data) {
      const status = data || {};
      const total = Number(status.total_matches || 0);
      const eligible = Number(status.eligible_for_training || 0);
      const connected = status.connected_sources || [];
      const missing = status.not_configured_sources || [];
      const health = status.source_health || [];
      const marketReady = health.some((item) => ["oddin_gg", "the_odds_api"].includes(item.source_id) && ["connected", "no_key_required"].includes(item.status));
      const liveReady = connected.includes("opendota") || health.some((item) => item.source_id === "opendota" && !["error", "unavailable", "rate_limited"].includes(item.status));
      const enrichmentReady = status.enrichment_ready !== false && eligible >= 10000;
      const checklist = [
        {
          name: "Live-матчи",
          state: liveReady ? "ok" : "warn",
          detail: liveReady ? "Список live/near матча загружается через доступные источники." : "Live-лента не подтверждена последней проверкой.",
          action: liveReady ? "Можно выбирать матч и пересчитывать прогноз." : "Проверьте OpenDota/PandaScore в разделе Данные."
        },
        {
          name: "База pro-матчей",
          state: eligible >= 10000 ? "ok" : total ? "warn" : "bad",
          detail: `Всего: ${total}. Пригодно для обучения: ${eligible}. Минимум: 10000.`,
          action: eligible >= 10000 ? "База достаточна для рабочего baseline." : "Доберите базу и повторите аудит."
        },
        {
          name: "Роли, линии, игроки",
          state: enrichmentReady ? "ok" : "warn",
          detail: status.enrichment_ready === false ? "Обогащение ролями/линиями неполное." : "Обогащение не блокирует текущий прогноз.",
          action: enrichmentReady ? "Можно использовать комфорт игроков и драфтовые факторы." : "Запустите обогащение базы в разделе Данные."
        },
        {
          name: "Рынок коэффициентов",
          state: marketReady ? "ok" : "warn",
          detail: marketReady ? "Odds provider подключен и может участвовать в прогнозе." : "Рынок может не учитываться автоматически.",
          action: marketReady ? "Проверьте сопоставление рынка на реальном матче." : "Настройте Oddin.gg или используйте ручные коэффициенты."
        },
        {
          name: "Источники API",
          state: missing.length ? "warn" : "ok",
          detail: `Подключены: ${connected.join(", ") || "нет"}. Не настроены: ${missing.join(", ") || "нет"}.`,
          action: missing.length ? "Откройте Данные и проверьте ключи." : "Все обязательные источники настроены."
        },
        {
          name: "Отчёты и диагностика",
          state: "ok",
          detail: "Есть экспорт прогноза, диагностика базы и полный self-test.",
          action: "Открывайте Техника для экспорта и Данные для отчётов."
        },
      ];
      $("readinessChecklist").innerHTML = checklist.map((item) => `
        <div class="check-card ${item.state}">
          <div class="check-top">
            <div class="check-name">${escapeHtml(item.name)}</div>
            <span class="chip ${item.state === "ok" ? "ok" : item.state === "bad" ? "bad" : "warn"}">${item.state === "ok" ? "работает" : item.state === "bad" ? "проблема" : "проверить"}</span>
          </div>
          <div class="check-detail">${escapeHtml(item.detail)}</div>
          <div class="check-action">${escapeHtml(item.action)}</div>
        </div>
      `).join("");
    }

    function sourceSettings() {
      const settings = {};
      document.querySelectorAll("[data-source-key]").forEach((input) => {
        if (input.value.trim()) settings[input.dataset.keyName] = input.value.trim();
      });
      return settings;
    }

    async function loadSources() {
      try {
        const response = await fetch("/api/sources");
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось загрузить источники");
        sourceCatalog = data.sources || [];
        renderSourceWizard(sourceCatalog);
      } catch (error) {
        $("sourceWizard").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
      }
    }

    function renderSourceWizard(sources) {
      if (!sources.length) {
        $("sourceWizard").innerHTML = `<div class="empty">Источники не описаны.</div>`;
        return;
      }
      $("sourceWizard").innerHTML = sources.map((source) => sourceCard(source)).join("");
      document.querySelectorAll("[data-action='save-source']").forEach((button) => button.addEventListener("click", () => saveSourceKey(button.dataset.sourceId)));
      document.querySelectorAll("[data-action='check-source']").forEach((button) => button.addEventListener("click", () => checkSource(button.dataset.sourceId)));
      document.querySelectorAll("[data-action='guide-source']").forEach((button) => button.addEventListener("click", () => showSetupGuide(button.dataset.sourceId)));
    }

    function sourceCard(source) {
      const needsKey = source.api_key_required || source.source_id === "datdota" || source.key_env_name === "OPENDOTA_API_KEY";
      const keyName = source.source_id === "datdota" ? "DATDOTA_BASE_URL" : source.key_env_name;
      const placeholder = source.source_id === "datdota" ? "https://... endpoint DatDota" : source.key_env_name || "ключ не обязателен";
      return `
        <div class="source-card" id="source-card-${escapeHtml(source.source_id)}">
          <div class="source-card-head">
            <div>
              <div class="source-title">${escapeHtml(source.display_name)}</div>
              <div class="source-meta">${escapeHtml(source.purpose)}</div>
            </div>
            <span class="source-status ${source.key_mask ? "partial" : "not_configured"}" id="source-status-${escapeHtml(source.source_id)}">${source.key_mask ? "ключ сохранен" : (source.api_key_required ? "не настроен" : "ключ необязателен")}</span>
          </div>
          <div class="source-meta"><strong>Нужно для:</strong> ${escapeHtml(source.required_for)}</div>
          <div class="source-meta"><strong>Дает:</strong> ${escapeHtml((source.expected_capabilities || []).join(", "))}</div>
          <div class="source-meta"><strong>Ограничения:</strong> ${escapeHtml((source.limitations || []).join(" "))}</div>
          ${needsKey ? `<input data-source-key data-key-name="${escapeHtml(keyName || "")}" id="source-key-${escapeHtml(source.source_id)}" type="password" autocomplete="off" placeholder="${escapeHtml(source.key_mask || placeholder)}">` : ""}
          <div class="mini-actions">
            <a class="button-link" href="${escapeHtml(source.setup_page_url)}" target="_blank" rel="noreferrer">${escapeHtml(source.setup_page_label)}</a>
            <a class="button-link" href="${escapeHtml(source.docs_page_url)}" target="_blank" rel="noreferrer">${escapeHtml(source.docs_page_label)}</a>
            <button class="ghost" data-action="guide-source" data-source-id="${escapeHtml(source.source_id)}">Инструкция</button>
            ${needsKey ? `<button class="ghost" data-action="save-source" data-source-id="${escapeHtml(source.source_id)}">Сохранить ключ</button>` : `<span></span>`}
            <button class="secondary" data-action="check-source" data-source-id="${escapeHtml(source.source_id)}">Проверить подключение</button>
          </div>
          <div class="source-meta" id="source-result-${escapeHtml(source.source_id)}">Последняя проверка: нет данных. ${source.key_mask ? "Сохранено: " + escapeHtml(source.key_mask) : ""}</div>
        </div>
      `;
    }

    async function saveSourceKey(sourceId) {
      const input = $(`source-key-${sourceId}`);
      if (!input || !input.value.trim()) {
        setSourceResult(sourceId, "Введите ключ или endpoint перед сохранением.", "not_configured");
        return;
      }
      try {
        const response = await fetch(`/api/sources/${encodeURIComponent(sourceId)}/save-key`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ value: input.value.trim() }) });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось сохранить ключ");
        input.value = "";
        setSourceResult(sourceId, `Сохранено: ${data.key_mask || "готово"}. Теперь можно проверить подключение.`, "partial");
      } catch (error) {
        setSourceResult(sourceId, error.message, "error");
      }
    }

    async function checkSource(sourceId) {
      setSourceResult(sourceId, "Проверяю подключение...", "partial");
      try {
        const response = await fetch(`/api/sources/${encodeURIComponent(sourceId)}/check`, { method: "POST" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Проверка не выполнена");
        renderSourceHealth(data);
      } catch (error) {
        setSourceResult(sourceId, error.message, "error");
      }
    }

    async function checkAllSources() {
      $("sourceStatus").textContent = "Проверяю все источники...";
      try {
        const response = await fetch("/api/sources/check-all", { method: "POST" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Проверка не выполнена");
        for (const item of data.sources || []) renderSourceHealth(item);
        $("sourceStatus").innerHTML = (data.sources || []).map((item) => `<div>${escapeHtml(item.source_id)}: ${escapeHtml(sourceStatusLabel(item.status))}${item.next_action_ru ? " · " + escapeHtml(item.next_action_ru) : ""}</div>`).join("");
      } catch (error) {
        $("sourceStatus").textContent = `Ошибка проверки источников: ${error.message}`;
      }
    }

    function renderSourceHealth(data) {
      const parts = [
        `Статус: ${sourceStatusLabel(data.status)}`,
        data.key_mask ? `ключ: ${data.key_mask}` : "",
        data.latency_ms ? `задержка: ${data.latency_ms} мс` : "",
        data.capabilities_available?.length ? `дает: ${data.capabilities_available.join(", ")}` : "",
        data.capabilities_missing?.length ? `не хватает: ${data.capabilities_missing.join(", ")}` : "",
        data.error_message_ru || "",
        data.next_action_ru || ""
      ].filter(Boolean);
      setSourceResult(data.source_id, parts.join("\\n"), data.status);
    }

    function setSourceResult(sourceId, text, status) {
      const result = $(`source-result-${sourceId}`);
      const badge = $(`source-status-${sourceId}`);
      if (result) result.textContent = text;
      if (badge) {
        badge.className = `source-status ${status || ""}`;
        badge.textContent = sourceStatusLabel(status) || status;
      }
    }

    async function showSetupGuide(sourceId) {
      try {
        const response = await fetch(`/api/sources/${encodeURIComponent(sourceId)}/setup-guide`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось открыть инструкцию");
        $("sourceStatus").textContent = `${data.source.display_name}\\n\\n${(data.steps || []).map((step, index) => `${index + 1}. ${step}`).join("\\n")}\\n\\nЧто скопировать: ${data.what_to_copy}\\nКуда вставить: ${data.where_to_paste}\\nПроверка: ${data.how_to_verify}`;
      } catch (error) {
        $("sourceStatus").textContent = `Ошибка инструкции: ${error.message}`;
      }
    }

    async function testDataCollection() {
      $("sourceStatus").textContent = "Запускаю тестовый сбор 20 матчей...";
      try {
        const response = await fetch("/api/database/test-collection", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ limit: 20 }) });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Тестовый сбор не выполнен");
        $("sourceStatus").textContent = [
          `Тестовый сбор завершен: ${data.stopped_reason}`,
          `Источники: ${(data.sources_used || []).join(", ") || "нет"}`,
          `Найдено: ${data.matches_discovered}, загружено: ${data.matches_loaded}, сохранено: ${data.matches_saved}, дубли: ${data.duplicates}`,
          `Пригодно для обучения: ${data.eligible_for_training}, исключено: ${data.not_eligible_for_training}`,
          `Нет ролей: ${data.missing_roles_count}, нет линий: ${data.missing_lanes_count}, нет рынка: ${data.missing_market_count}`,
          `Что дальше: ${(data.next_actions || []).join(" ")}`
        ].join("\\n");
        loadDatabaseStatus();
      } catch (error) {
        $("sourceStatus").textContent = `Ошибка тестового сбора: ${error.message}`;
      }
    }

    async function enrichDatabase() {
      $("sourceStatus").textContent = "Обогащаю локальную базу: роли, линии и базовая статистика игроков...";
      try {
        const response = await fetch("/api/database/enrich", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({}) });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Обогащение не выполнено");
        $("sourceStatus").textContent = [
          `Обогащение завершено: ${data.status}`,
          `Проверено матчей: ${data.processed}, обновлено: ${data.changed}, без raw: ${data.missing_raw}`,
          `Роли готовы: ${data.roles_ready}, линии готовы: ${data.lanes_ready}, статистика игроков готова: ${data.player_stats_ready}`,
          `Ошибки: ${(data.errors || []).join("; ") || "нет"}`,
          data.message || ""
        ].join("\\n");
        renderDatabaseStatus(data.database_status || {});
      } catch (error) {
        $("sourceStatus").textContent = `Ошибка обогащения: ${error.message}`;
      }
    }

    async function runIntegrityAudit() {
      $("sourceStatus").textContent = "Проверяю качество базы...";
      try {
        const response = await fetch("/api/database/integrity-audit", { method: "POST" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Аудит не выполнен");
        $("sourceStatus").textContent = [
          `Статус базы: ${data.status}`,
          `Общий балл: ${data.total_score}/100`,
          `Критические ошибки: ${(data.critical_errors || []).join(" ") || "нет"}`,
          `Предупреждения: ${(data.warnings || []).join(" ") || "нет"}`,
          `Что исправить: ${(data.next_actions || []).join(" ")}`
        ].join("\\n");
        loadDatabaseStatus();
      } catch (error) {
        $("sourceStatus").textContent = `Ошибка аудита: ${error.message}`;
      }
    }

    async function runSystemTest() {
      $("sourceStatus").textContent = "Запускаю полный тест всей программы: среда, .app, прогноз, драфт, экспорт, AI-status, источники, база, аудит, роли, рынок...";
      try {
        const response = await fetch("/api/system/self-test", { method: "POST" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Тест программы не выполнен");
        $("sourceStatus").textContent = renderSystemTestReport(data);
        loadDatabaseStatus();
      } catch (error) {
        $("sourceStatus").textContent = `Ошибка теста программы: ${error.message}`;
      }
    }

    async function runCollectionAudit() {
      $("sourceStatus").textContent = "Проверяю конвейер сбора данных...";
      $("collectionAuditPanel").innerHTML = `<div class="empty">Проверяю raw, processed, training, live, драфты, игроков, рынок...</div>`;
      try {
        const response = await fetch("/api/system/collection-audit", { method: "POST" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Аудит конвейера не выполнен");
        renderCollectionAudit(data);
        $("sourceStatus").textContent = renderCollectionAuditText(data);
      } catch (error) {
        $("collectionAuditPanel").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
        $("sourceStatus").textContent = `Ошибка аудита конвейера: ${error.message}`;
      }
    }

    function renderCollectionAudit(data) {
      const stages = data.stages || [];
      if (!stages.length) {
        $("collectionAuditPanel").innerHTML = `<div class="empty">Нет стадий проверки.</div>`;
        return;
      }
      $("collectionAuditPanel").innerHTML = stages.map((stage) => {
        const cls = stage.status === "ready" ? "ok" : stage.status === "broken" ? "bad" : "warn";
        const label = stage.status === "ready" ? "работает" : stage.status === "broken" ? "сломано" : "ограничено";
        return `
          <div class="quality-row">
            <div class="quality-name">${escapeHtml(stage.name)} <span class="chip ${cls}">${label}</span></div>
            <div class="quality-text">${escapeHtml(stage.details || "")}${stage.next_action ? `<br><strong>Что сделать:</strong> ${escapeHtml(stage.next_action)}` : ""}</div>
          </div>
        `;
      }).join("");
    }

    function renderCollectionAuditText(data) {
      const summary = data.summary || {};
      const stages = data.stages || [];
      const rows = stages.map((stage) => `- [${stage.status}] ${stage.name}: ${stage.details}${stage.next_action ? "\\n  Что сделать: " + stage.next_action : ""}`).join("\\n");
      const actions = (data.next_actions || []).map((item) => `- ${item}`).join("\\n") || "- действий нет";
      return [
        "АУДИТ КОНВЕЙЕРА СБОРА ДАННЫХ",
        `Статус: ${data.overall_status}`,
        `Стадий: ${summary.total_stages || 0} · работает: ${summary.ready || 0} · ограничено: ${summary.limited || 0} · сломано: ${summary.broken || 0}`,
        "",
        rows,
        "",
        "ЧТО ЧИНИТЬ",
        actions
      ].join("\\n");
    }

    async function runLiveSourceProbe() {
      $("sourceStatus").textContent = "Проверяю реальные ответы API...";
      $("liveSourceProbePanel").innerHTML = `<div class="empty">Проверяю OpenDota live/details, PandaScore, рынок и Oddin...</div>`;
      try {
        const response = await fetch("/api/system/live-source-probe", { method: "POST" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Живая проверка API не выполнена");
        renderLiveSourceProbe(data);
        $("sourceStatus").textContent = renderLiveSourceProbeText(data);
      } catch (error) {
        $("liveSourceProbePanel").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
        $("sourceStatus").textContent = `Ошибка живой проверки API: ${error.message}`;
      }
    }

    function renderLiveSourceProbe(data) {
      const probes = data.probes || [];
      if (!probes.length) {
        $("liveSourceProbePanel").innerHTML = `<div class="empty">Нет результатов API-проверки.</div>`;
        return;
      }
      $("liveSourceProbePanel").innerHTML = probes.map((probe) => {
        const cls = probe.status === "ready" ? "ok" : probe.status === "broken" ? "bad" : "warn";
        const label = probe.status === "ready" ? "работает" : probe.status === "broken" ? "сломано" : probe.status === "not_configured" ? "не настроено" : "ограничено";
        return `
          <div class="quality-row">
            <div class="quality-name">${escapeHtml(probe.name)} <span class="chip ${cls}">${label}</span></div>
            <div class="quality-text">${escapeHtml(probe.details || "")}${probe.next_action ? `<br><strong>Что сделать:</strong> ${escapeHtml(probe.next_action)}` : ""}</div>
          </div>
        `;
      }).join("");
    }

    function renderLiveSourceProbeText(data) {
      const summary = data.summary || {};
      const rows = (data.probes || []).map((probe) => `- [${probe.status}] ${probe.name}: ${probe.details}${probe.next_action ? "\\n  Что сделать: " + probe.next_action : ""}`).join("\\n");
      const actions = (data.next_actions || []).map((item) => `- ${item}`).join("\\n") || "- действий нет";
      return [
        "ЖИВАЯ ПРОВЕРКА API",
        `Статус: ${data.overall_status}`,
        `Проверок: ${summary.total_probes || 0} · работает: ${summary.ready || 0} · ограничено: ${summary.limited || 0} · сломано: ${summary.broken || 0}`,
        "",
        rows,
        "",
        "ЧТО ЧИНИТЬ",
        actions
      ].join("\\n");
    }

    function renderSystemTestReport(data) {
      const summary = data.summary || {};
      const database = data.database || {};
      const checks = data.checks || [];
      const badChecks = checks.filter((item) => item.status !== "ok");
      const topReasons = (database.top_exclusion_reasons || []).map((item) => `- ${item.reason}: ${item.count}`).join("\\n") || "- нет";
      const topMissing = (database.top_missing_fields || []).map((item) => `- ${item.field}: ${item.count}`).join("\\n") || "- нет";
      const checkedRows = checks.map((item) => `- [${item.status}] ${item.area}: ${item.name}`).join("\\n") || "- проверок нет";
      const problemRows = badChecks.map((item) => `- [${item.status}] ${item.area}: ${item.name}\\n  ${item.details}\\n  Что сделать: ${item.next_action || "нет действия"}`).join("\\n") || "- критичных проблем не найдено";
      const actions = (data.next_actions || []).map((item) => `- ${item}`).join("\\n") || "- действий нет";
      return [
        `ПОЛНЫЙ ТЕСТ ВСЕЙ ПРОГРАММЫ`,
        `Статус: ${data.overall_status}`,
        `Проверок: ${summary.total_checks || 0} · работает: ${summary.ok || 0} · предупреждений: ${summary.warnings || 0} · ошибок: ${summary.failures || 0}`,
        ``,
        `БАЗА`,
        `Всего: ${database.total_matches || 0} · пригодно: ${database.eligible_for_training || 0} · исключено: ${database.excluded_from_training || 0} · цель: ${database.target_min_matches || 10000}`,
        `Предупреждения: ${(database.warnings || []).join(" ") || "нет"}`,
        ``,
        `ПОЧЕМУ МАТЧИ ИСКЛЮЧЕНЫ`,
        topReasons,
        ``,
        `КАКИХ ПОЛЕЙ НЕ ХВАТАЕТ`,
        topMissing,
        ``,
        `ВСЕ ПРОВЕРКИ`,
        checkedRows,
        ``,
        `ПРОБЛЕМНЫЕ ПРОВЕРКИ`,
        problemRows,
        ``,
        `ЧТО ДЕЛАТЬ ДАЛЬШЕ`,
        actions
      ].join("\\n");
    }

    async function downloadDiagnosticReport(format) {
      try {
        const response = await fetch(`/api/database/diagnostic-report?format=${encodeURIComponent(format)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Отчет не готов");
        const content = data.content || "Отчет пуст.";
        $("sourceStatus").textContent = content;
        downloadTextFile(`oracle-dota-diagnostic-${timestampForFile()}.${format === "json" ? "json" : "md"}`, content, format === "json" ? "application/json" : "text/markdown");
      } catch (error) {
        $("sourceStatus").textContent = `Ошибка отчета: ${error.message}`;
      }
    }

    async function downloadSystemTestReport(format) {
      try {
        const response = await fetch("/api/system/self-test", { method: "POST" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Тест программы не выполнен");
        const content = format === "json" ? JSON.stringify(data, null, 2) : renderSystemTestReport(data);
        $("sourceStatus").textContent = format === "json" ? renderSystemTestReport(data) : content;
        downloadTextFile(`oracle-dota-system-test-${timestampForFile()}.${format === "json" ? "json" : "md"}`, content, format === "json" ? "application/json" : "text/markdown");
      } catch (error) {
        $("sourceStatus").textContent = `Ошибка скачивания теста: ${error.message}`;
      }
    }

    function downloadTextFile(filename, content, mimeType) {
      const blob = new Blob([content], { type: `${mimeType};charset=utf-8` });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    }

    function timestampForFile() {
      return new Date().toISOString().replaceAll(":", "-").replaceAll(".", "-");
    }

    function renderMatches(matches) {
      if (!matches.length) {
        $("matches").innerHTML = `<div class="empty">Матчи не найдены.</div>`;
        return;
      }
      const groups = { live: [], soon: [], recent: [] };
      for (const match of matches) {
        const key = groups[match.status] ? match.status : "recent";
        groups[key].push(match);
      }
      $("matches").innerHTML = "";
      for (const key of ["live", "soon", "recent"]) {
        if (!groups[key].length) continue;
        const group = document.createElement("div");
        group.className = "match-group";
        group.innerHTML = `<div class="group-title">${groupLabel(key)}</div>`;
        for (const match of groups[key]) {
          group.appendChild(matchButton(match));
        }
        $("matches").appendChild(group);
      }
    }

    function matchButton(match) {
      const button = document.createElement("button");
      button.className = "match";
      const hasDraft = match.lineups?.radiant?.heroes?.length === 5 && match.lineups?.dire?.heroes?.length === 5;
      const currentMap = match.current_map || null;
      const score = match.status === "live" && Number.isFinite(currentMap?.radiant_score ?? match.radiant_score) && Number.isFinite(currentMap?.dire_score ?? match.dire_score)
        ? `${currentMap?.radiant_score ?? match.radiant_score}:${currentMap?.dire_score ?? match.dire_score}`
        : "";
      button.innerHTML = `
        <div class="match-top">
          <span class="pill ${match.status}">${statusLabel(match.status)}</span>
          <span class="score">${escapeHtml(score)}</span>
        </div>
        <div class="teams">${escapeHtml(match.radiant_name)} vs ${escapeHtml(match.dire_name)}</div>
        <div class="meta">${escapeHtml(matchMeta(match))}</div>
        ${match.status === "live" ? liveBreakdownHtml(match) : ""}
        <div>${hasDraft ? '<span class="pill draft">драфт есть</span>' : ''}</div>
      `;
      button.addEventListener("click", () => selectMatch(match, button));
      return button;
    }

    function matchMeta(match) {
      const pieces = [when(match.start_time), `match ${match.match_id}`];
      if (match.status === "live") pieces.push(formatDuration(match.current_map?.duration_seconds ?? match.duration_seconds));
      if (match.source) pieces.push(match.source);
      return pieces.join(" · ");
    }

    function liveBreakdownHtml(match) {
      const series = match.series || {};
      const map = match.current_map || {};
      const draft = map.draft_complete || (match.lineups?.radiant?.heroes?.length === 5 && match.lineups?.dire?.heroes?.length === 5) ? "драфт полный" : "драфт неполный";
      const mapScore = Number.isFinite(map.radiant_score) && Number.isFinite(map.dire_score) ? `${map.radiant_score}:${map.dire_score}` : "счёт неизвестен";
      return `
        <div class="live-breakdown">
          <div class="live-row">
            <div class="live-row-label">Матч</div>
            <div class="live-row-value">${escapeHtml(series.label || (match.series_id ? `Серия ${match.series_id}` : "Серия не указана"))}</div>
          </div>
          <div class="live-row">
            <div class="live-row-label">Карта</div>
            <div class="live-row-value">${escapeHtml(map.label || `Карта ${match.match_id}`)} · ${escapeHtml(mapScore)} · ${escapeHtml(formatDuration(map.duration_seconds ?? match.duration_seconds))} · ${escapeHtml(draft)}</div>
          </div>
        </div>
      `;
    }

    function formatDuration(seconds) {
      const value = Math.max(0, Number(seconds) || 0);
      const minutes = Math.floor(value / 60);
      const rest = value % 60;
      return `${minutes}:${String(rest).padStart(2, "0")}`;
    }

    function selectMatch(match, element) {
      selectedMatchId = match.match_id;
      selectedLineups = match.lineups || null;
      selectedMatchMeta = match;
      document.querySelectorAll(".match").forEach((node) => node.classList.remove("selected"));
      element.classList.add("selected");
      $("teamAId").value = match.radiant_team_id;
      $("teamBId").value = match.dire_team_id;
      $("teamAName").value = match.radiant_name;
      $("teamBName").value = match.dire_name;
      $("sideA").value = "radiant";
      $("matchId").value = match.match_id;
      $("draftA").value = "";
      $("draftB").value = "";
      setForecastTeams(match.radiant_name, match.dire_name, 0, 0);
      $("summary").textContent = `${match.radiant_name} vs ${match.dire_name}`;
      $("matchTitle").textContent = `${match.radiant_name} vs ${match.dire_name}`;
      $("matchMetaSummary").textContent = matchMeta(match);
      renderCurrentMapSummary(match);
      $("leagueValue").textContent = match.league_id ? `League ${match.league_id}` : "нет данных";
      $("timeValue").textContent = when(match.start_time);
      $("seriesValue").textContent = match.series?.label || (match.series_id ? `series ${match.series_id}` : "нет данных");
      $("patchValue").textContent = "не указан";
      $("confidence").textContent = "Матч выбран";
      setStatus(`Выбран матч ${match.match_id}`);
      if (selectedLineups) {
        applyLineups(selectedLineups, "Драфт и игроки загружены из live-ленты.");
      } else if (match.can_load_detail === false) {
        $("draftStatus").textContent = `${match.source || "Источник"} дал матч, но не дал OpenDota match details. Драфт можно ввести вручную или дождаться OpenDota live-карты.`;
        renderLineup("radiantLineup", []);
        renderLineup("direLineup", []);
      } else {
        loadDraft(match.match_id);
      }
    }

    function renderCurrentMapSummary(match) {
      const map = match?.current_map || null;
      if (!map) {
        $("currentMapText").textContent = "Нет выбранной live-карты.";
        $("currentMapDraftBadge").textContent = "драфт: ожидание";
        $("currentMapDraftBadge").className = "chip warn";
        return;
      }
      const score = Number.isFinite(map.radiant_score) && Number.isFinite(map.dire_score) ? `${map.radiant_score}:${map.dire_score}` : "счёт неизвестен";
      const lead = Number(map.radiant_lead || 0);
      const leadText = lead ? ` · преимущество по золоту: ${lead > 0 ? "+" : ""}${lead}` : "";
      $("currentMapText").textContent = `${map.label || `Карта ${match.match_id}`} · match ${map.match_id || match.match_id} · ${score} · ${formatDuration(map.duration_seconds || 0)}${leadText}`;
      $("currentMapDraftBadge").textContent = map.draft_complete ? "драфт: полный" : "драфт: неполный";
      $("currentMapDraftBadge").className = `chip ${map.draft_complete ? "ok" : "warn"}`;
    }

    async function loadDraft(matchId = selectedMatchId) {
      if (!matchId) {
        $("draftStatus").textContent = "Нет выбранного матча.";
        return;
      }
      $("draftStatus").textContent = "Загружаю драфт и игроков...";
      renderLineup("radiantLineup", []);
      renderLineup("direLineup", []);
      try {
        const response = await fetch(`/api/match-detail?match_id=${encodeURIComponent(matchId)}`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось загрузить драфт");
        selectedLineups = data.lineups || null;
        applyLineups(data.lineups, data.message);
      } catch (error) {
        $("draftStatus").textContent = error.message;
        renderLineup("radiantLineup", []);
        renderLineup("direLineup", []);
      }
    }

    function applyLineups(lineups, message) {
      const radiant = lineups?.radiant || { players: [], heroes: [] };
      const dire = lineups?.dire || { players: [], heroes: [] };
      renderLineup("radiantLineup", radiant.players);
      renderLineup("direLineup", dire.players);
      if (radiant.heroes.length === 5) $("draftA").value = radiant.heroes.join(", ");
      if (dire.heroes.length === 5) $("draftB").value = dire.heroes.join(", ");
      $("draftStatus").textContent = message;
    }

    function renderLineup(containerId, players) {
      const container = $(containerId);
      if (!players || !players.length) {
        container.className = "muted";
        container.textContent = "Нет данных.";
        return;
      }
      container.className = "";
      container.innerHTML = players.map((player) => `
        <div class="lineup-row">
          <div class="lineup-player">${escapeHtml(player.player_name)}</div>
          <div class="lineup-hero">${escapeHtml(player.hero_name)}</div>
        </div>
      `).join("");
    }

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    async function predict() {
      $("predict").disabled = true;
      $("recalculate").disabled = true;
      setStatus("Считаю прогноз...");
      $("summary").textContent = "Считаю прогноз...";
      $("criteria").innerHTML = `<div class="empty">Загружаю историю команд и критерии.</div>`;
      $("dataQuality").innerHTML = `<div class="empty">Проверяю источники данных.</div>`;
      $("draftBreakdown").innerHTML = `<div class="empty">Собираю драфтовый разбор.</div>`;
      $("draftDelta").innerHTML = `<div class="empty">Сравниваю pre-draft и post-draft.</div>`;
      $("aiAnalysis").innerHTML = `<div class="empty">Готовлю AI-аудит и критику прогноза.</div>`;
      const payload = {
        team_a_id: $("teamAId").value,
        team_b_id: $("teamBId").value,
        team_a_name: $("teamAName").value,
        team_b_name: $("teamBName").value,
        side_a: $("sideA").value,
        limit: $("limit").value,
        draft_a: $("draftA").value,
        draft_b: $("draftB").value,
        match_id: $("matchId").value,
        hero_stats_path: $("heroStatsPath").value,
        weights_path: $("weightsPath").value,
        odds_a: $("oddsA").value,
        odds_b: $("oddsB").value,
        cache_ttl: $("cacheTtl").value,
        lineups: selectedLineups,
        target_start_time: selectedMatchMeta?.start_time || "",
        prediction_timestamp: Math.floor(Date.now() / 1000),
        league_id: selectedMatchMeta?.league_id || "",
        series_type: selectedMatchMeta?.series_id ? `series ${selectedMatchMeta.series_id}` : "",
        radiant_team_id: selectedMatchMeta?.radiant_team_id || "",
        dire_team_id: selectedMatchMeta?.dire_team_id || "",
        match_status: selectedMatchMeta?.status || "",
        use_elo: $("useElo").value === "true",
        ai_settings: aiSettings(),
        external_context: externalContexts
      };
      try {
        const response = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось посчитать прогноз");
        lastPrediction = data.prediction;
        renderPrediction(data.prediction);
        setStatus("Прогноз готов");
      } catch (error) {
        $("summary").textContent = "Ошибка прогноза";
        $("criteria").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
        $("dataQuality").innerHTML = `<div class="empty">Расчёт не завершён.</div>`;
        $("draftBreakdown").innerHTML = `<div class="empty">Драфтовый разбор не построен.</div>`;
        $("draftDelta").innerHTML = `<div class="empty">Pre/Post сравнение не построено.</div>`;
        $("aiAnalysis").innerHTML = `<div class="empty">AI-анализ не построен.</div>`;
        $("whyList").innerHTML = `<li>Нет результата.</li>`;
        $("riskList").innerHTML = `<li>${escapeHtml(error.message)}</li>`;
        setStatus("Ошибка");
      } finally {
        $("predict").disabled = false;
        $("recalculate").disabled = false;
      }
    }

    async function recalculatePrediction() {
      if (!selectedMatchId) {
        setStatus("Сначала выбери матч.");
        return;
      }
      setStatus("Обновляю live-данные и пересчитываю прогноз...");
      try {
        const response = await fetch(`/api/matches?limit=${encodeURIComponent($("matchLimit").value || 30)}`);
        const data = await response.json();
        if (response.ok) {
          const fresh = (data.matches || []).find((match) => String(match.match_id) === String(selectedMatchId));
          if (fresh) {
            selectedMatchMeta = fresh;
            selectedLineups = fresh.lineups || selectedLineups;
            renderCurrentMapSummary(fresh);
            $("matchMetaSummary").textContent = matchMeta(fresh);
            if (selectedLineups) applyLineups(selectedLineups, "Live-данные обновлены перед пересчётом.");
          }
        }
      } catch (error) {
        setStatus(`Не удалось обновить live-ленту, пересчитываю по текущим данным: ${error.message}`);
      }
      await predict();
    }

    function renderPrediction(prediction) {
      const a = prediction.team_a_probability;
      const b = prediction.team_b_probability;
      const leader = a >= b ? prediction.team_a : prediction.team_b;
      $("summary").textContent = `${leader}: ${pct(Math.max(a, b))}`;
      $("confidence").textContent = `Уверенность: ${prediction.confidence}`;
      setForecastTeams(prediction.team_a, prediction.team_b, a, b);
      renderDataChips(prediction);
      renderMarket(prediction);
      renderFactors(prediction);
      renderSummary(prediction);
      renderDraftDelta(prediction);
      renderQuality(prediction);
      renderDraftBreakdown(prediction);
      renderAIAnalysis(prediction);
      renderExternalContext(prediction.external_context || externalContexts);
      renderInsights(prediction);
      renderPostMatchWinnerOptions(prediction);
      $("rawJson").textContent = JSON.stringify(prediction, null, 2);
    }

    function renderPostMatchWinnerOptions(prediction) {
      $("actualWinner").innerHTML = `
        <option value="team_a">${escapeHtml(prediction.team_a || "Команда A")}</option>
        <option value="team_b">${escapeHtml(prediction.team_b || "Команда B")}</option>
      `;
    }

    function setForecastTeams(nameA, nameB, probA, probB) {
      $("teamAResultName").textContent = nameA || "-";
      $("teamBResultName").textContent = nameB || "-";
      $("teamAResultPct").textContent = pct(probA || 0);
      $("teamBResultPct").textContent = pct(probB || 0);
      $("splitA").style.width = `${Math.max(0, Math.min(100, (probA || 0) * 100))}%`;
      $("splitB").style.width = `${Math.max(0, Math.min(100, (probB || 0) * 100))}%`;
      $("splitALabel").textContent = `${nameA || "A"} ${pct(probA || 0)}`;
      $("splitBLabel").textContent = `${nameB || "B"} ${pct(probB || 0)}`;
      $("teamABox").classList.toggle("leader", (probA || 0) >= (probB || 0) && (probA || 0) > 0);
      $("teamBBox").classList.toggle("leader", (probB || 0) > (probA || 0));
    }

    function renderSummary(prediction) {
      const leader = prediction.team_a_probability >= prediction.team_b_probability ? prediction.team_a : prediction.team_b;
      const diff = Math.abs(prediction.team_a_probability - prediction.team_b_probability);
      const q = prediction.data_quality || {};
      const aiStatus = prediction.ai_analysis?.ai_status || {};
      const ml = prediction.ml_result || {};
      $("matchTitle").textContent = `${prediction.team_a} vs ${prediction.team_b}`;
      $("modeBadge").className = "chip ok";
      $("modeBadge").textContent = `режим: ${modeLabel(prediction.prediction_mode)}`;
      $("dataBadge").className = `chip ${qualityClass(q.score)}`;
      $("dataBadge").textContent = `данные: ${qualityLevel(q.score)} ${q.score ?? "n/a"}/100`;
      $("aiBadge").className = `chip ${aiStatus.connected ? "ok" : "warn"}`;
      $("aiBadge").textContent = `ИИ: ${aiStatus.connected ? "подключен" : aiStatus.status === "mock" ? "mock/отключен" : "отключен"}`;
      $("calibrationBadge").className = `chip ${ml.used_ml ? "ok" : "warn"}`;
      $("calibrationBadge").textContent = ml.used_ml ? `калибровка: ${ml.calibration_status}` : "калибровка: heuristic";
      $("matchMetaSummary").textContent = `Фаворит: ${leader}. Разница вероятностей: ${(diff * 100).toFixed(1)} п.п. Вероятность модели, не гарантия результата.`;
      $("leagueValue").textContent = selectedMatchMeta?.league_id ? `League ${selectedMatchMeta.league_id}` : "нет данных";
      $("timeValue").textContent = selectedMatchMeta?.start_time ? when(selectedMatchMeta.start_time) : "нет данных";
      $("seriesValue").textContent = selectedMatchMeta?.series_id ? `series ${selectedMatchMeta.series_id}` : "нет данных";
      $("patchValue").textContent = q.patch || "не указан";
      $("probabilityNotice").className = q.score < 35 ? "notice critical" : "notice";
      $("probabilityNotice").textContent = q.score < 35
        ? "Прогноз построен на слабых данных. Использовать с осторожностью. Вероятность модели, не гарантия результата."
        : "Вероятность модели, не гарантия результата.";
    }

    function renderDraftDelta(prediction) {
      const draft = prediction.draft_breakdown;
      if (!draft) {
        const mode = prediction.prediction_mode === "draft_in_progress"
          ? "Драфт не завершен, оценка предварительная."
          : "Драфт еще не доступен. Показывается только pre-draft прогноз.";
        $("draftDelta").innerHTML = `<div class="empty">${escapeHtml(mode)}</div>`;
        return;
      }
      const delta = Number(draft.draft_probability_delta || 0);
      const beneficiary = Math.abs(delta) < 0.005 ? "никто явно" : (delta > 0 ? prediction.team_a : prediction.team_b);
      const rows = [
        ["До драфта", `${prediction.team_a} ${pct(draft.pre_draft_probability || prediction.model_probability || prediction.team_a_probability)}`],
        ["После драфта", `${prediction.team_a} ${pct(draft.post_draft_probability || prediction.team_a_probability)}`],
        ["Изменение", `${(delta * 100).toFixed(1)} п.п.`],
        ["Кто выиграл от драфта", beneficiary],
        ["Причины", (draft.main_reasons_for_delta || []).join("; ") || "нет явного изменения"]
      ];
      $("draftDelta").innerHTML = rows.map(([name, value]) => `
        <div class="quality-row">
          <div class="quality-name">${escapeHtml(name)}</div>
          <div class="quality-text">${escapeHtml(value)}</div>
        </div>
      `).join("");
    }

    function renderExternalContext(items) {
      const rows = Array.isArray(items) ? items : [];
      if (!rows.length) {
        $("externalContextPanel").innerHTML = `<div class="empty">Подтвержденный внешний контекст не найден.</div>`;
        return;
      }
      $("externalContextPanel").innerHTML = rows.map((item) => `
        <div class="quality-row">
          <div class="quality-name">${escapeHtml(item.context_type || "other")} · ${escapeHtml(item.team || "матч")}</div>
          <div class="quality-text">
            ${escapeHtml(item.summary || "")}<br>
            Источник: <a href="${escapeHtml(item.source_url || "#")}" target="_blank" rel="noreferrer">${escapeHtml(item.source_name || "source")}</a>
            · confidence ${escapeHtml(item.confidence ?? "n/a")}
          </div>
        </div>
      `).join("");
    }

    function renderDataChips(prediction) {
      const info = prediction.criteria.filter(isInformational);
      const chips = info.slice(0, 4).map((criterion) => {
        const status = criterionShortStatus(criterion);
        const cls = status === "успешно" ? "ok" : "warn";
        return `<span class="chip ${cls}">${escapeHtml(criterion.label)}: ${status}</span>`;
      });
      if (prediction.prediction_mode) {
        chips.unshift(`<span class="chip ok">Режим: ${modeLabel(prediction.prediction_mode)}</span>`);
      }
      if (prediction.data_quality) {
        const cls = prediction.data_quality.score >= 70 ? "ok" : "warn";
        chips.unshift(`<span class="chip ${cls}">Качество данных: ${prediction.data_quality.score}/100</span>`);
      }
      if (!prediction.criteria.some((criterion) => criterion.key === "market_odds" && criterion.available)) {
        chips.push(`<span class="chip warn">Рынок: не найден</span>`);
      } else {
        chips.push(`<span class="chip ok">Рынок: учтён</span>`);
      }
      if (prediction.leakage_report) {
        const cls = prediction.leakage_report.leakage_check_passed ? "ok" : "warn";
        chips.push(`<span class="chip ${cls}">Утечка: ${prediction.leakage_report.leakage_check_passed ? "проверено" : "неполно"}</span>`);
      }
      $("dataChips").innerHTML = chips.length ? chips.join("") : `<span class="chip ok">Данные получены</span>`;
    }

    function renderMarket(prediction) {
      const criterion = (prediction.criteria || []).find((item) => item.key === "market_odds");
      const snapshot = prediction.market_snapshot || null;
      if (snapshot && snapshot.no_vig_probability_a != null && snapshot.no_vig_probability_b != null) {
        const books = snapshot.bookmaker_count || (snapshot.bookmakers || []).length || 0;
        $("marketStatus").innerHTML = [
          `<strong>Найден и учтён.</strong> ${escapeHtml(snapshot.provider || "Источник рынка")}.`,
          `${escapeHtml(prediction.team_a)} ${pct(snapshot.no_vig_probability_a)} · ${escapeHtml(prediction.team_b)} ${pct(snapshot.no_vig_probability_b)}.`,
          `Средние коэффициенты: ${num(snapshot.average_odds_a || snapshot.odds_a)} vs ${num(snapshot.average_odds_b || snapshot.odds_b)}.`,
          `Букмекеров: ${books}. Надёжность: ${escapeHtml(snapshot.reliability || "не указана")}.`,
          snapshot.matched_event ? `Сопоставлено с матчем: ${escapeHtml(snapshot.matched_event)}.` : ""
        ].join("<br>");
        return;
      }
      if (criterion && criterion.available) {
        $("marketStatus").innerHTML = `<strong>Учтён вручную.</strong> ${escapeHtml(prediction.team_a)} ${pct((criterion.team_a_percent || 0) / 100)} · ${escapeHtml(prediction.team_b)} ${pct((criterion.team_b_percent || 0) / 100)}.`;
        return;
      }
      const note = (prediction.notes || []).find((item) => String(item).includes("Oddin") || String(item).includes("Odds") || String(item).includes("рынок") || String(item).includes("Коэффициенты"));
      $("marketStatus").innerHTML = `<strong>Не учтён.</strong> ${escapeHtml(note || "Oddin.gg/The Odds API не нашли подходящий рынок или ключи не подключены.")}`;
    }

    function renderFactors(prediction) {
      const rows = prediction.criteria
        .filter((criterion) => !isInformational(criterion))
        .filter((criterion) => activeTab === "all" || categoryOf(criterion) === activeTab)
        .sort((x, y) => Math.abs(y.contribution) - Math.abs(x.contribution));
      if (!rows.length) {
        $("criteria").innerHTML = `<div class="empty">В этой группе пока нет факторов.</div>`;
        return;
      }
      $("criteria").innerHTML = rows.map((criterion) => factorCard(criterion, prediction)).join("");
    }

    function factorCard(criterion, prediction) {
      const normalized = normalizedPercents(criterion);
      const edge = !criterion.available || Math.abs(criterion.advantage) < 0.03
        ? "нейтрально"
        : (criterion.advantage > 0 ? prediction.team_a : prediction.team_b);
      const status = criterion.available ? "" : "мало данных";
      return `
        <div class="factor-card">
          <div>
            <div class="factor-title">${escapeHtml(criterion.label)}</div>
            <div class="factor-sub">${escapeHtml(status || criterion.explanation || "")}</div>
          </div>
          <div>
            <div class="factor-meter">
              <div class="factor-a" style="width: ${normalized.a.toFixed(2)}%;"></div>
              <div class="factor-b" style="width: ${normalized.b.toFixed(2)}%;"></div>
            </div>
            <div class="factor-numbers">
              <span>${escapeHtml(prediction.team_a)} ${pct100(normalized.a)}</span>
              <span>${escapeHtml(prediction.team_b)} ${pct100(normalized.b)}</span>
            </div>
          </div>
          <div class="edge">${escapeHtml(edge)}</div>
        </div>
      `;
    }

    function renderQuality(prediction) {
      const rows = prediction.criteria.filter(isInformational);
      const qualityRows = [];
      if (prediction.data_quality) {
        const q = prediction.data_quality;
        qualityRows.push(`
          <div class="quality-row">
            <div class="quality-name">Data Quality Score</div>
            <div class="quality-text">${q.score}/100 · ${escapeHtml(q.level)} · Team A карт: ${q.team_a_matches_used ?? "?"} · Team B карт: ${q.team_b_matches_used ?? "?"}</div>
          </div>
          <div class="quality-row">
            <div class="quality-name">Статус данных</div>
            <div class="quality-text">target_start_time: ${q.target_start_time_known ? "есть" : "нет"} · патч: ${q.patch || "не указан"} · составы: ${q.lineups_known ? "известны" : "нет данных"} · драфт: ${q.draft_complete ? "полный" : q.draft_available ? "неполный" : "нет"}</div>
          </div>
          <div class="quality-row">
            <div class="quality-name">Critical</div>
            <div class="quality-text">${escapeHtml((q.blocking_issues || []).join("; ") || "нет")}</div>
          </div>
          <div class="quality-row">
            <div class="quality-name">Warning</div>
            <div class="quality-text">${escapeHtml((q.warnings || []).join("; ") || "нет")}</div>
          </div>
          <div class="quality-row">
            <div class="quality-name">Missing data</div>
            <div class="quality-text">${escapeHtml((q.missing_data || []).join("; ") || "нет")}</div>
          </div>
          <div class="quality-row">
            <div class="quality-name">Recommendations</div>
            <div class="quality-text">${escapeHtml((q.recommendations || []).join("; ") || "нет")}</div>
          </div>
        `);
      }
      if (prediction.leakage_report) {
        const leak = prediction.leakage_report;
        qualityRows.push(`
          <div class="quality-row">
            <div class="quality-name">Проверка утечки</div>
            <div class="quality-text">${leak.leakage_check_passed ? "пройдена" : "неполная"} · target исключён: ${leak.excluded_target_match ? "да" : "нет"} · будущих карт исключено: ${leak.excluded_future_matches_count}</div>
          </div>
        `);
      }
      for (const warning of prediction.technical_warnings || []) {
        qualityRows.push(`
          <div class="quality-row">
            <div class="quality-name">Техническое предупреждение</div>
            <div class="quality-text">${escapeHtml(warning)}</div>
          </div>
        `);
      }
      const infoRows = rows.map((criterion) => `
        <div class="quality-row">
          <div class="quality-name">${escapeHtml(criterion.label)}</div>
          <div class="quality-text">${escapeHtml(criterionStatus(criterion))}</div>
        </div>
      `);
      $("dataQuality").innerHTML = [...qualityRows, ...infoRows].join("") || `<div class="empty">Нет отдельных информационных статусов.</div>`;
    }

    function renderDraftBreakdown(prediction) {
      const draft = prediction.draft_breakdown;
      if (!draft) {
        $("draftBreakdown").innerHTML = `<div class="empty">Драфт отсутствует или текущий режим не использует драфтовые факторы.</div>`;
        return;
      }
      const rows = [
        ["Прогноз до пиков", pct(draft.pre_draft_probability || 0)],
        ["Прогноз после пиков", pct(draft.post_draft_probability || 0)],
        ["Изменение после драфта", `${((draft.draft_probability_delta || 0) * 100).toFixed(1)} п.п.`],
        ["Draft confidence", pct(draft.draft_confidence || 0)],
        ["Линии", laneSummary(draft.lane_breakdown)],
        ["Синергия", deltaSummary(draft.synergy_breakdown?.synergy_delta)],
        ["Контрпики", deltaSummary(draft.counter_breakdown?.counter_delta)],
        ["Комфорт игроков", deltaSummary(draft.comfort_breakdown?.player_delta)],
        ["Комфорт команды", deltaSummary(draft.comfort_breakdown?.team_delta)],
        ["Win condition Team A", draft.win_conditions?.team_a_win_condition || "нет данных"],
        ["Win condition Team B", draft.win_conditions?.team_b_win_condition || "нет данных"],
        ["Причины изменения", (draft.main_reasons_for_delta || []).join("; ")],
        ["Предупреждения", (draft.draft_warnings || []).slice(0, 5).join("; ") || "нет критичных предупреждений"]
      ];
      $("draftBreakdown").innerHTML = rows.map(([name, value]) => `
        <div class="quality-row">
          <div class="quality-name">${escapeHtml(name)}</div>
          <div class="quality-text">${escapeHtml(value)}</div>
        </div>
      `).join("");
    }

    function renderAIAnalysis(prediction) {
      const ai = prediction.ai_analysis;
      if (!ai) {
        $("aiAnalysis").innerHTML = `<div class="empty">AI-блок отключен или не построен. Основной прогноз работает без него.</div>`;
        return;
      }
      const risks = ai.forecast_risks || {};
      const audit = ai.data_audit || {};
      const draft = ai.draft_analysis || {};
      const status = ai.enabled ? `${ai.provider} · ${ai.model}` : "ИИ-анализ отключен. Укажите API-ключ в настройках или .env";
      $("aiAnalysis").innerHTML = `
        <div class="quality-row">
          <div class="quality-name">Статус AI</div>
          <div class="quality-text">${escapeHtml(status)}</div>
        </div>
        <details open>
          <summary>AI Report</summary>
          <div class="details-body">${escapeHtml(ai.final_human_report || ai.summary || "нет текста")}<br>${escapeHtml(ai.why_favorite || "")}</div>
        </details>
        <details>
          <summary>AI Data Auditor</summary>
          <div class="details-body">${escapeHtml(audit.full_data_audit_text || audit.short_user_warning || "нет данных")}<br>${escapeHtml((audit.main_data_problems || []).join("; ") || "критичных проблем не найдено")}<br>Проверить вручную: ${escapeHtml((ai.manual_checks || []).join("; ") || "нет обязательных проверок")}</div>
        </details>
        <details>
          <summary>AI Draft Analyst</summary>
          <div class="details-body">${escapeHtml(draft.summary || "нет полного драфта")}<br>Линии: ${escapeHtml(draft.lanes || "нет данных")}<br>Синергия: ${escapeHtml(draft.synergy || "нет данных")}<br>Контрпики: ${escapeHtml(draft.counters || "нет данных")}<br>Win conditions: ${escapeHtml(formatWinConditions(draft.win_conditions))}</div>
        </details>
        <details>
          <summary>AI External Context</summary>
          <div class="details-body">${escapeHtml(ai.external_context_summary || "Подтвержденный внешний контекст не найден.")}</div>
        </details>
        <details>
          <summary>AI Forecast Critic</summary>
          <div class="details-body">${escapeHtml(risks.full_critic_text || risks.short_critic_summary || "риски не выделены")}<br>Сценарий победы андердога: ${escapeHtml(ai.scenario_where_underdog_wins || "нет данных")}<br>Хрупкие предположения: ${escapeHtml((risks.fragile_assumptions || []).join("; ") || "нет данных")}</div>
        </details>
      `;
    }

    function formatWinConditions(value) {
      if (!value) return "нет данных";
      if (typeof value === "string") return value;
      return Object.entries(value).map(([team, text]) => `${team}: ${text}`).join("; ");
    }

    function laneSummary(lane) {
      if (!lane) return "нет данных";
      return `Radiant ${pct(lane.lane_score_radiant || 0)} · Dire ${pct(lane.lane_score_dire || 0)} · mid: ${lane.mid_result?.expected_lane_outcome || "неизвестно"}`;
    }

    function deltaSummary(delta) {
      const value = Number(delta || 0);
      if (Math.abs(value) < 0.03) return "примерно равно";
      return value > 0 ? `преимущество Team A (${value.toFixed(2)})` : `преимущество Team B (${Math.abs(value).toFixed(2)})`;
    }

    function renderInsights(prediction) {
      const leader = prediction.team_a_probability >= prediction.team_b_probability ? prediction.team_a : prediction.team_b;
      const positive = prediction.criteria
        .filter((criterion) => !isInformational(criterion) && criterion.available)
        .filter((criterion) => leader === prediction.team_a ? criterion.advantage > 0.03 : criterion.advantage < -0.03)
        .sort((x, y) => Math.abs(y.contribution) - Math.abs(x.contribution))
        .slice(0, 4);
      $("whyList").innerHTML = positive.length
        ? positive.map((criterion) => `<li>${escapeHtml(criterion.label)}: преимущество ${escapeHtml(leader)}.</li>`).join("")
        : `<li>Ключевые факторы близки к нейтральным.</li>`;

      const risks = [
        ...(prediction.data_quality?.blocking_issues || []),
        ...(prediction.data_quality?.missing_data || []).slice(0, 3),
        ...prediction.criteria
          .filter((criterion) => !criterion.available)
          .slice(0, 3)
          .map((criterion) => `${criterion.label}: недостаточно данных.`),
        ...(prediction.notes || []).slice(0, 3)
      ];
      $("riskList").innerHTML = risks.length
        ? risks.map((note) => `<li>${escapeHtml(note)}</li>`).join("")
        : `<li>Критичных предупреждений нет.</li>`;
    }

    async function runPostMatchReview() {
      if (!lastPrediction) {
        setStatus("Сначала сделай прогноз.");
        return;
      }
      $("postMatchReviewPanel").innerHTML = `<div class="empty">Разбираю матч и ищу переломные моменты...</div>`;
      try {
        const response = await fetch("/api/post-match-review", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prediction: lastPrediction,
            match_id: $("matchId").value,
            actual_result: {
              team_a_won: $("actualWinner").value === "team_a",
              note: $("actualResultNote").value
            }
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Не удалось разобрать матч");
        renderPostMatchReview(data.review);
        setStatus("Разбор после матча готов");
      } catch (error) {
        $("postMatchReviewPanel").innerHTML = `<div class="empty">${escapeHtml(error.message)}</div>`;
        setStatus("Ошибка post-match разбора");
      }
    }

    function renderPostMatchReview(review) {
      const timeline = review.timeline_diagnosis || {};
      const learning = review.learning_signal || {};
      const points = timeline.turning_points || [];
      const objectives = timeline.objective_notes || [];
      const fights = timeline.teamfight_notes || [];
      const rows = [
        `<div class="quality-row">
          <div class="quality-name">${review.correct ? "Прогноз подтвердился" : "Прогноз не сбылся"}</div>
          <div class="quality-text">Прогноз: ${escapeHtml(review.predicted_winner)} · факт: ${escapeHtml(review.actual_winner)} · ${escapeHtml(review.probability_was_justified)}</div>
        </div>`,
        `<div class="quality-row">
          <div class="quality-name">Вывод по минутам</div>
          <div class="quality-text">${escapeHtml(timeline.summary || "Недостаточно timeline-данных.")}</div>
        </div>`,
        `<div class="quality-row">
          <div class="quality-name">Сигнал для обучения: ${escapeHtml(learning.signal || "unknown")}</div>
          <div class="quality-text">${escapeHtml(review.can_improve_future_forecasts || "нет вывода")}<br>${escapeHtml((learning.recommended_actions || []).join("; "))}</div>
        </div>`
      ];
      if (points.length) {
        rows.push(`<div class="quality-row"><div class="quality-name">Переломные отрезки</div><div class="quality-text">${points.map((point) => escapeHtml(`${point.from_minute}-${point.to_minute} мин: ${point.gold_swing > 0 ? "+" : ""}${point.gold_swing} золота Team A · ${point.severity}`)).join("<br>")}</div></div>`);
      }
      if (objectives.length || fights.length) {
        rows.push(`<div class="quality-row"><div class="quality-name">События карты</div><div class="quality-text">${[...objectives, ...fights].slice(0, 6).map((item) => escapeHtml(item.interpretation || "")).join("<br>")}</div></div>`);
      }
      if ((review.factors_that_failed || []).length) {
        rows.push(`<div class="quality-row"><div class="quality-name">Факторы, которые увели прогноз</div><div class="quality-text">${review.factors_that_failed.map(escapeHtml).join("<br>")}</div></div>`);
      }
      $("postMatchReviewPanel").innerHTML = rows.join("");
    }

    function isInformational(criterion) {
      return INFORMATIONAL_CRITERIA.has(criterion.key);
    }

    function categoryOf(criterion) {
      if (criterion.key.startsWith("draft_") || criterion.key.startsWith("hero_stats_")) return "draft";
      return CATEGORY_BY_KEY[criterion.key] || "team";
    }

    function normalizedPercents(criterion) {
      const a = Number(criterion.team_a_percent);
      const b = Number(criterion.team_b_percent);
      const total = a + b;
      if (Number.isFinite(total) && total > 0) {
        const normalizedA = Math.max(0, Math.min(100, (a / total) * 100));
        return { a: normalizedA, b: 100 - normalizedA };
      }
      const fromAdvantage = Math.max(0, Math.min(100, ((Number(criterion.advantage) || 0) + 1) * 50));
      return { a: fromAdvantage, b: 100 - fromAdvantage };
    }

    function criterionShortStatus(criterion) {
      const average = (Number(criterion.team_a_percent || 0) + Number(criterion.team_b_percent || 0)) / 2;
      if (criterion.available && average >= 80) return "успешно";
      if (average >= 40) return "частично";
      return "нет данных";
    }

    function criterionStatus(criterion) {
      const status = criterionShortStatus(criterion);
      const details = criterion.explanation ? ` ${criterion.explanation}` : "";
      return `${status}.${details}`;
    }

    function modeLabel(mode) {
      return {
        pre_draft: "до драфта",
        draft_in_progress: "драфт идёт",
        post_draft: "после драфта"
      }[mode] || mode;
    }

    function qualityLevel(score) {
      const value = Number(score || 0);
      if (value >= 85) return "high";
      if (value >= 60) return "medium";
      if (value >= 35) return "low";
      return "critical";
    }

    function qualityClass(score) {
      const level = qualityLevel(score);
      return level === "high" || level === "medium" ? "ok" : "warn";
    }

    function aiSettings() {
      const mode = $("aiMode").value;
      return {
        AI_ENABLED: $("aiEnabled").value,
        AI_PROVIDER: $("aiProvider").value,
        AI_MODEL: mode === "premium" ? "gpt-5.5-pro" : ($("aiModel").value || "gpt-5.5"),
        AI_MODEL_PREMIUM: "gpt-5.5-pro",
        AI_REASONING_EFFORT: $("aiReasoning").value,
        AI_API_KEY: $("aiApiKey").value,
        AI_TIMEOUT: $("aiTimeout").value,
        AI_MOCK_MODE: $("aiProvider").value === "mock" ? "true" : "false"
      };
    }

    function maskKey(value) {
      const key = String(value || "").trim();
      if (!key) return "";
      if (key.length <= 8) return `${key.slice(0, 2)}...${key.slice(-2)}`;
      return `${key.slice(0, 3)}...${key.slice(-4)}`;
    }

    async function checkAIConnection() {
      $("aiConnectionStatus").textContent = "Проверяю подключение ИИ...";
      try {
        const response = await fetch("/api/check-ai", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ai_settings: aiSettings() })
        });
        const status = await response.json();
        if (!response.ok) throw new Error(status.error || "Не удалось проверить ИИ");
        $("aiConnectionStatus").textContent = status.message || "Статус ИИ получен.";
        $("aiKeyMask").textContent = status.masked_key ? `Ключ: ${status.masked_key}` : "Ключ не указан. Полный ключ не показывается.";
        $("aiBadge").className = `chip ${status.connected ? "ok" : "warn"}`;
        $("aiBadge").textContent = `ИИ: ${status.connected ? "подключен" : status.status === "mock" ? "mock/отключен" : "отключен"}`;
      } catch (error) {
        $("aiConnectionStatus").textContent = "Ошибка подключения ИИ. Проверьте ключ и модель.";
      }
    }

    function addExternalContext() {
      const sourceName = $("contextSourceName").value.trim();
      const sourceUrl = $("contextSourceUrl").value.trim();
      const summary = $("contextSummary").value.trim();
      if (!sourceName || !sourceUrl || !summary) {
        $("externalContextList").textContent = "Укажи источник, ссылку и краткое описание. Без источника факт не будет добавлен.";
        return;
      }
      const published = Date.parse($("contextPublishedAt").value);
      const item = {
        source_name: sourceName,
        source_url: sourceUrl,
        published_at: Number.isFinite(published) ? Math.floor(published / 1000) : null,
        team: $("contextTeam").value.trim(),
        context_type: $("contextType").value,
        summary,
        confidence: Number($("contextConfidence").value || 0.6),
        raw_text_excerpt: ""
      };
      externalContexts.push(item);
      renderExternalContext(externalContexts);
      $("externalContextList").textContent = `Добавлено источников: ${externalContexts.length}`;
      for (const id of ["contextSourceName", "contextSourceUrl", "contextPublishedAt", "contextTeam", "contextSummary"]) $(id).value = "";
    }

    async function exportReport(format) {
      if (!lastPrediction) {
        $("exportOutput").value = "Сначала сделай прогноз.";
        return;
      }
      const response = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ format, prediction: lastPrediction })
      });
      const data = await response.json();
      $("exportOutput").value = response.ok ? data.content : (data.error || "Ошибка экспорта");
    }

    function applyViewSettings() {
      document.body.classList.toggle("compact", $("viewDensity").value === "compact");
      document.body.classList.toggle("hide-technical", $("showTechnical").value !== "true");
      document.body.classList.toggle("hide-ai", $("showAi").value !== "true");
      document.body.classList.toggle("debug", $("debugJson").value === "true");
    }

    function clearAll() {
      for (const id of ["teamAId", "teamBId", "teamAName", "teamBName", "draftA", "draftB", "matchId", "oddsA", "oddsB"]) $(id).value = "";
      $("sideA").value = "unknown";
      $("summary").textContent = "Матч не выбран";
      $("matchTitle").textContent = "Матч не выбран";
      $("matchMetaSummary").textContent = "Выбери live/ближайший матч слева или введи команды вручную.";
      renderCurrentMapSummary(null);
      $("modeBadge").className = "chip warn";
      $("modeBadge").textContent = "режим: ожидание";
      $("dataBadge").className = "chip warn";
      $("dataBadge").textContent = "данные: ожидание";
      $("aiBadge").className = "chip warn";
      $("aiBadge").textContent = "ИИ: отключен";
      $("calibrationBadge").className = "chip warn";
      $("calibrationBadge").textContent = "калибровка: heuristic";
      $("leagueValue").textContent = "нет данных";
      $("timeValue").textContent = "нет данных";
      $("seriesValue").textContent = "нет данных";
      $("patchValue").textContent = "не указан";
      $("probabilityNotice").className = "notice";
      $("probabilityNotice").textContent = "Вероятность модели, не гарантия результата.";
      $("confidence").textContent = "Ожидание данных";
      setForecastTeams("-", "-", 0.5, 0.5);
      $("criteria").innerHTML = `<div class="empty">После расчёта здесь появятся ключевые преимущества по каждому фактору.</div>`;
      $("dataQuality").innerHTML = `<div class="empty">Статус источников появится после прогноза.</div>`;
      $("draftBreakdown").innerHTML = `<div class="empty">После расчёта здесь появятся линии, синергия, контрпики, комфорт и win conditions.</div>`;
      $("draftDelta").innerHTML = `<div class="empty">Драфт еще не доступен. Показывается только pre-draft прогноз.</div>`;
      $("aiAnalysis").innerHTML = `<div class="empty">После прогноза здесь появится объяснение, проверка данных, внешний контекст и критика прогноза.</div>`;
      $("externalContextPanel").innerHTML = `<div class="empty">Подтвержденный внешний контекст не найден.</div>`;
      $("exportOutput").value = "";
      $("rawJson").textContent = "Debug JSON скрыт по умолчанию.";
      $("dataChips").innerHTML = `<span class="chip warn">Ожидается расчёт</span>`;
      $("whyList").innerHTML = `<li>Нет рассчитанного прогноза.</li>`;
      $("riskList").innerHTML = `<li>Нет рассчитанного прогноза.</li>`;
      $("postMatchReviewPanel").innerHTML = `<div class="empty">После завершения карты выбери победителя и нажми разбор. Отчет покажет ошибочные факторы, переломы по минутам и сигнал для обучения.</div>`;
      $("draftStatus").textContent = "Нет выбранного матча.";
      renderLineup("radiantLineup", []);
      renderLineup("direLineup", []);
      selectedMatchId = null;
      selectedLineups = null;
      selectedMatchMeta = null;
      lastPrediction = null;
      externalContexts = [];
      $("externalContextList").textContent = "Подтвержденный внешний контекст не найден.";
      document.querySelectorAll(".match").forEach((node) => node.classList.remove("selected"));
      setStatus("Готов к прогнозу");
    }

    $("refreshMatches").addEventListener("click", loadMatches);
    $("updateDatabase").addEventListener("click", updateDatabase);
    $("checkAllSources").addEventListener("click", checkAllSources);
    $("testCollection").addEventListener("click", testDataCollection);
    $("runCollectionAudit").addEventListener("click", runCollectionAudit);
    $("refreshCollectionAudit").addEventListener("click", runCollectionAudit);
    $("runLiveSourceProbe").addEventListener("click", runLiveSourceProbe);
    $("refreshLiveSourceProbe").addEventListener("click", runLiveSourceProbe);
    $("enrichDatabase").addEventListener("click", enrichDatabase);
    $("runSystemTest").addEventListener("click", runSystemTest);
    $("runIntegrityAudit").addEventListener("click", runIntegrityAudit);
    $("downloadDiagnosticMd").addEventListener("click", () => downloadDiagnosticReport("markdown"));
    $("downloadDiagnosticJson").addEventListener("click", () => downloadDiagnosticReport("json"));
    $("downloadSystemTestMd").addEventListener("click", () => downloadSystemTestReport("markdown"));
    $("downloadSystemTestJson").addEventListener("click", () => downloadSystemTestReport("json"));
    $("refreshDraft").addEventListener("click", () => loadDraft($("matchId").value || selectedMatchId));
    $("matchLimit").addEventListener("change", loadMatches);
    $("predict").addEventListener("click", predict);
    $("recalculate").addEventListener("click", recalculatePrediction);
    $("postMatchReview").addEventListener("click", runPostMatchReview);
    $("clear").addEventListener("click", clearAll);
    $("checkAi").addEventListener("click", checkAIConnection);
    $("addContext").addEventListener("click", addExternalContext);
    $("exportMarkdown").addEventListener("click", () => exportReport("markdown"));
    $("exportJson").addEventListener("click", () => exportReport("json"));
    for (const id of ["viewDensity", "showTechnical", "showAi", "debugJson"]) {
      $(id).addEventListener("change", applyViewSettings);
    }
    $("aiMode").addEventListener("change", () => {
      $("aiModel").value = $("aiMode").value === "premium" ? "gpt-5.5-pro" : "gpt-5.5";
    });
    document.querySelectorAll(".tab").forEach((button) => {
      button.addEventListener("click", () => {
        activeTab = button.dataset.tab;
        document.querySelectorAll(".tab").forEach((node) => node.classList.toggle("active", node === button));
        if (lastPrediction) renderFactors(lastPrediction);
      });
    });
    setupPageLayout();
    applyViewSettings();
    checkAIConnection();
    loadSources();
    loadDatabaseStatus();
    loadMatches();

    // Быстрый переход в технический лист из верхней панели.
    (function () {
      var btn = document.getElementById("techToggleBtn");
      if (!btn) return;
      btn.addEventListener("click", function () {
        if (typeof switchPage === "function") switchPage("techPage");
      });
    })();
