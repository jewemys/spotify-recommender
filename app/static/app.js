/* ==========================================================================
   Spotify Aero Recommender — Frontend Controller (Zero-Emoji Win7 Aero)
   ========================================================================== */

(() => {
  "use strict";

  const ICON_LIKE =
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3H14z"></path><path d="M7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path></svg>';

  const ICON_SKIP =
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3H10z"></path><path d="M17 2h2.67A2.31 2.31 0 0 1 22 4v7a2.31 2.31 0 0 1-2.33 2H17"></path></svg>';

  const state = {
    sessionId: localStorage.getItem("aero_session_id") || `aero_${Math.random().toString(36).slice(2, 12)}`,
    oauthEnabled: false,
    oauthAuthenticated: false,
    oauthDisabledReason: "",
    activePlaylistTrackIds: [],
    activePlaylistName: "",
    samplePlaylists: [],
    userPlaylists: [],
    pendingExportTrack: null,
  };

  localStorage.setItem("aero_session_id", state.sessionId);

  const $ = (id) => document.getElementById(id);

  let toastTimer = null;
  function showToast(msg, duration = 3000) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), duration);
  }

  function showStatus(msg, isError = false) {
    const el = $("status-banner");
    el.textContent = msg;
    el.classList.toggle("error", isError);
    el.classList.remove("hidden");
  }

  function hideStatus() {
    $("status-banner").classList.add("hidden");
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ------------------------------------------------------------------------
  // Tabs
  // ------------------------------------------------------------------------
  function setupTabs() {
    const tabs = document.querySelectorAll(".aero-tab");
    tabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        tabs.forEach((t) => {
          const active = t.dataset.tab === target;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        document.querySelectorAll(".tab-pane").forEach((pane) => {
          pane.classList.toggle("active", pane.id === `pane-${target}`);
        });
      });
    });
  }

  // ------------------------------------------------------------------------
  // API Helpers
  // ------------------------------------------------------------------------
  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Request failed (${res.status})`);
    }
    return data;
  }

  // ------------------------------------------------------------------------
  // Config & OAuth
  // ------------------------------------------------------------------------
  async function loadHealthAndConfig() {
    try {
      const [health, cfg] = await Promise.all([apiJson("/api/health"), apiJson("/api/config")]);
      $("catalog-chip").textContent = `${Number(health.catalog_size).toLocaleString()} Tracks`;
      state.oauthEnabled = Boolean(cfg.oauth_enabled);
      state.oauthAuthenticated = Boolean(cfg.oauth_authenticated);
      state.oauthDisabledReason = cfg.oauth_disabled_reason || "";
      renderOAuthState();
    } catch (err) {
      showStatus(`Could not reach backend: ${err.message}`, true);
    }
  }

  function renderOAuthState() {
    const statusChip = $("oauth-status-chip");
    const disabledBox = $("oauth-disabled-box");
    const loginBox = $("oauth-login-box");
    const connectedBox = $("oauth-connected-box");
    const tabSpotify = $("tab-spotify");

    disabledBox.classList.add("hidden");
    loginBox.classList.add("hidden");
    connectedBox.classList.add("hidden");

    if (!state.oauthEnabled) {
      statusChip.textContent = "Guest Mode";
      statusChip.classList.remove("tag-accent");
      tabSpotify.title = state.oauthDisabledReason;
      $("oauth-disabled-reason").textContent = state.oauthDisabledReason;
      disabledBox.classList.remove("hidden");
    } else if (state.oauthAuthenticated) {
      statusChip.textContent = "Spotify Connected";
      statusChip.classList.add("tag-accent");
      tabSpotify.title = "Connected to Spotify";
      connectedBox.classList.remove("hidden");
      loadUserPlaylists();
    } else {
      statusChip.textContent = "Spotify Ready";
      statusChip.classList.remove("tag-accent");
      tabSpotify.title = "Connect your Spotify account";
      loginBox.classList.remove("hidden");
    }
  }

  async function loadUserPlaylists() {
    const grid = $("user-playlists-grid");
    try {
      const data = await apiJson("/api/me/playlists");
      state.userPlaylists = data.playlists || [];
      if (!state.userPlaylists.length) {
        grid.innerHTML = `<div class="loading-box">No playlists found on your Spotify account.</div>`;
        return;
      }
      grid.innerHTML = state.userPlaylists
        .map(
          (pl) => `
          <div class="sample-card">
            <div>
              <h3>${escapeHtml(pl.name)}</h3>
              <p>${pl.tracks_total} tracks</p>
            </div>
            <button type="button" class="aero-btn btn-primary btn-sm" data-spotify-pl-id="${escapeHtml(pl.id)}" data-spotify-pl-name="${escapeHtml(pl.name)}">
              Analyze Playlist
            </button>
          </div>`
        )
        .join("");

      grid.querySelectorAll("[data-spotify-pl-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const url = `https://open.spotify.com/playlist/${btn.dataset.spotifyPlId}`;
          analyzeFromUrl(url, btn.dataset.spotifyPlName);
        });
      });
    } catch (err) {
      grid.innerHTML = `<div class="loading-box">${escapeHtml(err.message)}</div>`;
    }
  }

  // ------------------------------------------------------------------------
  // Sample Playlists
  // ------------------------------------------------------------------------
  async function loadSamplePlaylists() {
    const grid = $("sample-playlists-grid");
    try {
      const data = await apiJson("/api/sample-playlists");
      state.samplePlaylists = data.playlists || [];
      grid.innerHTML = state.samplePlaylists
        .map(
          (pl) => `
          <div class="sample-card">
            <div>
              <h3>${escapeHtml(pl.name)}</h3>
              <p>${escapeHtml(pl.description)}</p>
              <div class="genre-row">
                ${(pl.genres || []).map((g) => `<span class="genre-tag">${escapeHtml(g)}</span>`).join("")}
                <span class="genre-tag">${pl.track_count} tracks</span>
              </div>
            </div>
            <button type="button" class="aero-btn btn-primary btn-sm" data-sample-id="${escapeHtml(pl.id)}">
              Load &amp; Recommend
            </button>
          </div>`
        )
        .join("");

      grid.querySelectorAll("[data-sample-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const pl = state.samplePlaylists.find((p) => p.id === btn.dataset.sampleId);
          if (pl) analyzeFromTrackIds(pl.track_ids, pl.name);
        });
      });
    } catch (err) {
      grid.innerHTML = `<div class="loading-box">Failed to load sample playlists: ${escapeHtml(err.message)}</div>`;
    }
  }

  // ------------------------------------------------------------------------
  // Recommendations
  // ------------------------------------------------------------------------
  async function analyzeFromTrackIds(trackIds, label = "Selected Playlist") {
    hideStatus();
    state.activePlaylistTrackIds = trackIds;
    state.activePlaylistName = label;
    showStatus(`Clustering sub-vibes for "${label}"...`);
    try {
      const data = await apiJson("/api/recommend/from-tracks", {
        method: "POST",
        body: JSON.stringify({
          track_ids: trackIds,
          session_id: state.sessionId,
          top_k: 10,
          serendipity_slots: 1,
        }),
      });
      hideStatus();
      renderResults(data);
    } catch (err) {
      showStatus(err.message, true);
    }
  }

  async function analyzeFromUrl(url, label = "Public Spotify Playlist") {
    hideStatus();
    showStatus("Fetching and matching tracks from Spotify...");
    try {
      const data = await apiJson("/api/recommend/from-url", {
        method: "POST",
        body: JSON.stringify({
          url,
          session_id: state.sessionId,
          top_k: 10,
          serendipity_slots: 1,
        }),
      });
      state.activePlaylistName = label;
      state.activePlaylistTrackIds = [];
      hideStatus();
      renderResults(data);
      showToast(`Matched ${data.matched_count} tracks (${data.unmatched_count} not in local catalog)`);
    } catch (err) {
      showStatus(err.message, true);
    }
  }

  async function submitFeedback(trackId, clusterId, rating, trackName, clusterLabel) {
    try {
      const body = {
        session_id: state.sessionId,
        track_id: trackId,
        cluster_id: clusterId,
        rating,
        top_k: 10,
      };
      if (state.activePlaylistTrackIds.length > 0) {
        body.playlist_track_ids = state.activePlaylistTrackIds;
      }
      const data = await apiJson("/api/feedback", {
        method: "POST",
        body: JSON.stringify(body),
      });
      renderResults(data);

      if (rating === 1) {
        showToast(`Liked "${trackName}" - updated ${clusterLabel || `Cluster ${clusterId + 1}`}`);
      } else {
        const boostMsg = data.feedback_summary?.serendipity_boosted
          ? " | Discovery boosted to 2 slots"
          : "";
        showToast(`Skipped "${trackName}" - excluded from session${boostMsg}`);
      }
    } catch (err) {
      showStatus(`Feedback error: ${err.message}`, true);
    }
  }

  // ------------------------------------------------------------------------
  // Render Results
  // ------------------------------------------------------------------------
  function renderResults(data) {
    $("results-section").classList.remove("hidden");
    $("latency-chip").textContent = `${data.inference_ms} ms`;

    const fb = data.feedback_summary || { n_likes: 0, n_dislikes: 0, serendipity_boosted: false };
    $("stat-likes").textContent = `${fb.n_likes} Likes`;
    $("stat-dislikes").textContent = `${fb.n_dislikes} Dislikes`;
    $("stat-serendipity").textContent = `${data.serendipity_slots} Discovery ${data.serendipity_slots === 1 ? "Slot" : "Slots"}`;

    $("cluster-subtitle").textContent =
      `${state.activePlaylistName ? state.activePlaylistName + " | " : ""}` +
      `Detected k=${data.optimal_k} sub-vibes from ${data.matched_count} matched tracks`;

    // Render sharp Win7 Cluster Summary Tiles
    const clusterContainer = $("cluster-orbs");
    clusterContainer.innerHTML = (data.clusters || [])
      .map((c) => {
        const pct = Math.round(c.share * 100);
        const genres = (c.top_genres || [])
          .slice(0, 3)
          .map((g) => `<span class="genre-tag">${escapeHtml(g)}</span>`)
          .join("");
        return `
          <div class="cluster-tile ${c.is_primary ? "is-primary" : ""}">
            <div class="cluster-tile-head">
              <span class="cluster-name">${escapeHtml(c.vibe_label)}</span>
              <span class="cluster-share">${pct}%</span>
            </div>
            <div class="sim-track">
              <div class="sim-fill" style="width:${pct}%"></div>
            </div>
            <div class="cluster-meta">${c.size} ${c.size === 1 ? "track" : "tracks"}${c.is_primary ? " (Primary)" : ""}</div>
            <div class="genre-row">${genres}</div>
          </div>`;
      })
      .join("");

    // Render Recommendations
    const exportDisabledAttr = state.oauthAuthenticated
      ? ""
      : `disabled title="${escapeHtml(state.oauthEnabled ? "Connect your Spotify account to export tracks" : state.oauthDisabledReason)}"`;

    const recsList = $("recommendations-list");
    recsList.innerHTML = (data.recommendations || [])
      .map((rec) => {
        const simPct = Math.max(0, Math.min(100, Math.round(rec.similarity_score * 100)));
        const serClass = rec.is_serendipity ? "is-serendipity" : "";
        const clusterLabel = rec.cluster_label || `Cluster ${rec.cluster_id + 1}`;
        const serBadge = rec.is_serendipity
          ? `<span class="status-tag tag-discovery">Serendipity Discovery</span>`
          : "";
        const genres = String(rec.track_genre || "")
          .split(",")
          .map((g) => g.trim())
          .filter(Boolean)
          .slice(0, 2)
          .map((g) => `<span class="genre-tag">${escapeHtml(g)}</span>`)
          .join("");

        return `
          <article class="rec-card ${serClass}">
            <div class="rec-info">
              <h3 class="rec-title">${escapeHtml(rec.track_name)}</h3>
              <p class="rec-artist">${escapeHtml(rec.artists)}</p>
              <div class="rec-badges">
                <span class="status-tag">${escapeHtml(clusterLabel)}</span>
                ${serBadge}
                ${genres}
              </div>
            </div>

            <div class="sim-meter">
              <div class="sim-label-row">
                <span>${rec.is_serendipity ? "Discovery" : "Match"}</span>
                <span>${simPct}%</span>
              </div>
              <div class="sim-track">
                <div class="sim-fill" style="width:${simPct}%"></div>
              </div>
            </div>

            <div class="rec-actions">
              <button
                type="button"
                class="aero-btn btn-like feedback-btn"
                data-fb-track="${escapeHtml(rec.track_id)}"
                data-fb-cluster="${rec.cluster_id}"
                data-fb-cluster-label="${escapeHtml(clusterLabel)}"
                data-fb-rating="1"
                data-fb-name="${escapeHtml(rec.track_name)}"
                aria-label="Like ${escapeHtml(rec.track_name)}"
              >${ICON_LIKE} Like</button>
              <button
                type="button"
                class="aero-btn btn-skip feedback-btn"
                data-fb-track="${escapeHtml(rec.track_id)}"
                data-fb-cluster="${rec.cluster_id}"
                data-fb-cluster-label="${escapeHtml(clusterLabel)}"
                data-fb-rating="-1"
                data-fb-name="${escapeHtml(rec.track_name)}"
                aria-label="Skip ${escapeHtml(rec.track_name)}"
              >${ICON_SKIP} Skip</button>
              <button
                type="button"
                class="aero-btn export-btn"
                data-export-track="${escapeHtml(rec.track_id)}"
                data-export-name="${escapeHtml(rec.track_name)}"
                ${exportDisabledAttr}
              >+ Add to Spotify</button>
            </div>
          </article>`;
      })
      .join("");

    recsList.querySelectorAll("[data-fb-track]").forEach((btn) => {
      btn.addEventListener("click", () => {
        submitFeedback(
          btn.dataset.fbTrack,
          Number(btn.dataset.fbCluster),
          Number(btn.dataset.fbRating),
          btn.dataset.fbName,
          btn.dataset.fbClusterLabel
        );
      });
    });

    recsList.querySelectorAll("[data-export-track]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!state.oauthAuthenticated) return;
        openExportModal(btn.dataset.exportTrack, btn.dataset.exportName);
      });
    });
  }

  // ------------------------------------------------------------------------
  // Export Modal
  // ------------------------------------------------------------------------
  function openExportModal(trackId, trackName) {
    state.pendingExportTrack = { trackId, trackName };
    $("export-track-label").textContent = `Choose a destination playlist for "${trackName}":`;
    const list = $("export-playlists-list");
    if (!state.userPlaylists.length) {
      list.innerHTML = `<div class="loading-box">No Spotify playlists loaded. Open the Connect Spotify tab to refresh.</div>`;
    } else {
      list.innerHTML = state.userPlaylists
        .map(
          (pl) => `
          <button type="button" class="aero-btn" data-dest-pl="${escapeHtml(pl.id)}" data-dest-name="${escapeHtml(pl.name)}">
            + ${escapeHtml(pl.name)} (${pl.tracks_total})
          </button>`
        )
        .join("");
      list.querySelectorAll("[data-dest-pl]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            await apiJson(`/api/playlists/${btn.dataset.destPl}/add`, {
              method: "POST",
              body: JSON.stringify({ track_id: trackId }),
            });
            $("export-modal").classList.add("hidden");
            showToast(`Added "${trackName}" to "${btn.dataset.destName}"`);
          } catch (err) {
            showToast(`Export failed: ${err.message}`);
          }
        });
      });
    }
    $("export-modal").classList.remove("hidden");
  }

  // ------------------------------------------------------------------------
  // Init
  // ------------------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", () => {
    setupTabs();
    loadHealthAndConfig();
    loadSamplePlaylists();

    $("url-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const val = $("playlist-url-input").value.trim();
      if (val) analyzeFromUrl(val, "Public Spotify Playlist");
    });

    $("oauth-logout-btn").addEventListener("click", async () => {
      await apiJson("/auth/logout", { method: "POST" });
      state.oauthAuthenticated = false;
      renderOAuthState();
      showToast("Disconnected from Spotify");
    });

    $("export-modal-close").addEventListener("click", () => {
      $("export-modal").classList.add("hidden");
    });

    const params = new URLSearchParams(window.location.search);
    if (params.get("oauth") === "connected") {
      showToast("Connected to Spotify. Select a playlist to analyze.");
      window.history.replaceState({}, document.title, "/");
    } else if (params.get("oauth") === "error") {
      showStatus(`Spotify OAuth failed: ${params.get("reason") || "unknown error"}`, true);
      window.history.replaceState({}, document.title, "/");
    }
  });
})();
