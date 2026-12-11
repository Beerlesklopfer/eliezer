// Visitor statistics (Matomo) only after consent. Until "Accept" nothing
// is loaded from the Matomo server and no cookie is set. The decision is kept
// in localStorage ("eliezer-stats" = "yes" | "no"); the footer link
// "Statistics settings" opens the banner again to change it.
(function () {
  'use strict';

  var KEY = 'eliezer-stats';
  var me = document.currentScript;
  var url = me && me.dataset.url;
  var site = me && me.dataset.site;
  if (!url || !site) { return; }

  function load() {
    if (window._elagerMatomo) { return; }
    window._elagerMatomo = true;
    // Matomo's standard tracking code
    var _paq = window._paq = window._paq || [];
    _paq.push(['trackPageView']);
    _paq.push(['enableLinkTracking']);
    _paq.push(['setTrackerUrl', url + 'matomo.php']);
    _paq.push(['setSiteId', site]);
    var d = document, g = d.createElement('script'), s = d.getElementsByTagName('script')[0];
    g.async = true; g.src = url + 'matomo.js'; s.parentNode.insertBefore(g, s);
  }

  // remove Matomo's cookies (_pk_id, _pk_ses, ...) after a withdrawal
  function dropCookies() {
    document.cookie.split(';').forEach(function (c) {
      var name = c.split('=')[0].trim();
      if (name.indexOf('_pk_') === 0 || name.indexOf('mtm_') === 0) {
        document.cookie = name + '=; Max-Age=0; path=/; SameSite=Lax';
        document.cookie = name + '=; Max-Age=0; path=/; domain=' + location.hostname + '; SameSite=Lax';
      }
    });
  }

  function get() {
    try { return localStorage.getItem(KEY); } catch (e) { return null; }
  }
  function set(v) {
    try { localStorage.setItem(KEY, v); } catch (e) { /* private mode: ask again next time */ }
  }

  var banner = document.getElementById('stats');
  var opener = null;
  // room below the footer, so the bar never covers it (any font size)
  function pad() {
    document.body.style.paddingBottom = (banner && !banner.hidden) ? (banner.offsetHeight + 16) + 'px' : '';
  }
  function show() {
    if (!banner) { return; }
    banner.hidden = false;
    pad();
  }
  function hide() {
    if (!banner) { return; }
    banner.hidden = true;
    pad();
    if (opener) { opener.focus(); opener = null; }
  }
  window.addEventListener('resize', pad);

  if (banner) {
    banner.querySelector('[data-choice="yes"]').addEventListener('click', function () {
      set('yes'); hide(); load();
    });
    banner.querySelector('[data-choice="no"]').addEventListener('click', function () {
      set('no');
      if (window._elagerMatomo && window._paq) { window._paq.push(['deleteCookies']); }
      dropCookies(); hide();
      // a tracker that is already running keeps counting this page: reload
      if (window._elagerMatomo) { location.reload(); }
    });
  }
  document.querySelectorAll('[data-stats-settings]').forEach(function (a) {
    a.hidden = false;
    a.addEventListener('click', function (e) {
      e.preventDefault();
      opener = a;
      show();
      if (banner) { banner.focus({ preventScroll: true }); }
    });
  });

  var v = get();
  if (v === 'yes') { load(); } else if (v !== 'no') { show(); }
}());
