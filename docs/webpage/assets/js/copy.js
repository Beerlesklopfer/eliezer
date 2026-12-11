
// Copy button for every code block of the text pages. Without JavaScript
// the blocks stay as they are.
(function () {
  'use strict';

  // The texts come in the language of the page, from the script tag (layouts/baseof.html).
  var data = (document.currentScript || {}).dataset || {};
  var say = {
    copy: data.copy || 'Copy',
    copyLabel: data.copyLabel || 'Copy code to the clipboard',
    copied: data.copied || 'Copied',
    copiedStatus: data.copiedStatus || 'Code copied',
    notCopied: data.notCopied || 'Not copied',
    notCopiedStatus: data.notCopiedStatus || 'Copying failed – please select the text by hand'
  };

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
    btn.textContent = say.copy;
    btn.setAttribute('aria-label', say.copyLabel);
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
        btn.textContent = say.copied;
        status.textContent = say.copiedStatus;
      }, function () {
        btn.textContent = say.notCopied;
        status.textContent = say.notCopiedStatus;
      }).then(function () {
        clearTimeout(timer);
        timer = setTimeout(function () {
          btn.textContent = say.copy;
          status.textContent = '';
        }, 2000);
      });
    });
  });
}());
