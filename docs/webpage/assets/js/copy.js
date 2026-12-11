
// Copy button for every code block of the text pages. Without JavaScript
// the blocks stay as they are.
(function () {
  'use strict';

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text);
    }
    // fallback (http preview): a hidden textarea and execCommand
    return new Promise(function (resolve, reject) {
      var ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      var ok = false;
      try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
      document.body.removeChild(ta);
      if (ok) { resolve(); } else { reject(new Error('copy')); }
    });
  }

  document.querySelectorAll('.prose pre').forEach(function (pre) {
    var box = document.createElement('div');
    box.className = 'codeblock';
    pre.parentNode.insertBefore(box, pre);
    box.appendChild(pre);

    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'kopieren';
    btn.textContent = 'Copy';
    btn.setAttribute('aria-label', 'Copy code to the clipboard');
    var status = document.createElement('span');
    status.className = 'sr-status';
    status.setAttribute('role', 'status');
    box.insertBefore(btn, pre);
    box.appendChild(status);

    var timer;
    btn.addEventListener('click', function () {
      var code = pre.querySelector('code') || pre;
      var text = code.textContent.replace(/\n$/, '');
      copyText(text).then(function () {
        btn.textContent = 'Copied';
        status.textContent = 'Code copied';
      }, function () {
        btn.textContent = 'Not copied';
        status.textContent = 'Copying failed – please select the text by hand';
      }).then(function () {
        clearTimeout(timer);
        timer = setTimeout(function () {
          btn.textContent = 'Copy';
          status.textContent = '';
        }, 2000);
      });
    });
  });
}());
