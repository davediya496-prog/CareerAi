// CareerAI client-side enhancements (drag-and-drop upload, alerts auto-dismiss, tooltips)

document.addEventListener("DOMContentLoaded", () => {
  // Enable Bootstrap tooltips if present
  if (window.bootstrap) {
    document.querySelectorAll('[data-bs-toggle="tooltip"]').forEach((el) => {
      new bootstrap.Tooltip(el);
    });
  }

  // Drag-and-drop upload zone
  const dropzone = document.getElementById("resumeDropzone");
  const fileInput = document.getElementById("resumeFileInput");
  const fileInfo = document.getElementById("selectedFileInfo");
  const fileNameEl = document.getElementById("selectedFileName");
  const fileSizeEl = document.getElementById("selectedFileSize");
  const uploadForm = document.getElementById("resumeUploadForm");
  const loadingOverlay = document.getElementById("uploadLoadingOverlay");

  const formatBytes = (bytes) => {
    if (!bytes) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  };

  const updateFilePreview = (file) => {
    if (!file || !fileInfo) return;
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (!["pdf", "docx"].includes(ext)) {
      alert("Please select a valid PDF or DOCX resume file.");
      if (fileInput) fileInput.value = "";
      fileInfo.classList.add("d-none");
      fileInfo.classList.remove("d-flex");
      return;
    }
    if (fileNameEl) fileNameEl.textContent = file.name;
    if (fileSizeEl) fileSizeEl.textContent = `${formatBytes(file.size)} • ${ext.toUpperCase()}`;
    fileInfo.classList.remove("d-none");
    fileInfo.classList.add("d-flex");
  };

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", () => fileInput.click());

    ["dragenter", "dragover"].forEach((evtName) => {
      dropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add("drag-active");
      });
    });

    ["dragleave", "drop"].forEach((evtName) => {
      dropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove("drag-active");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer?.files;
      if (files && files.length > 0) {
        fileInput.files = files;
        updateFilePreview(files[0]);
      }
    });

    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files.length > 0) {
        updateFilePreview(fileInput.files[0]);
      }
    });
  }

  if (uploadForm && loadingOverlay) {
    uploadForm.addEventListener("submit", () => {
      if (fileInput && fileInput.files && fileInput.files.length > 0) {
        loadingOverlay.classList.add("active");
      }
    });
  }

  // Password visibility toggle buttons
  document.querySelectorAll("[data-toggle-password]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-toggle-password");
      const input = document.getElementById(targetId);
      if (!input) return;
      const isHidden = input.type === "password";
      input.type = isHidden ? "text" : "password";
      const icon = btn.querySelector("i");
      if (icon) {
        icon.classList.toggle("bi-eye", !isHidden);
        icon.classList.toggle("bi-eye-slash", isHidden);
      }
      btn.setAttribute("aria-label", isHidden ? "Hide password" : "Show password");
    });
  });

  // Progressive enhancement: AJAX Save / Unsave job bookmarks
  document.querySelectorAll("form.js-bookmark-form").forEach((form) => {
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = form.querySelector("button[type='submit']");
      if (btn) btn.disabled = true;
      try {
        const res = await fetch(form.action, {
          method: "POST",
          body: new FormData(form),
          headers: { "X-Requested-With": "XMLHttpRequest" },
        });
        if (!res.ok) {
          form.submit();
          return;
        }
        const data = await res.json();
        if (data && data.ok) {
          const saved = Boolean(data.saved);
          const jobId = data.job_id;
          form.action = saved ? `/jobs/${jobId}/unsave` : `/jobs/${jobId}/save`;
          if (btn) {
            btn.classList.toggle("btn-cai-primary", saved);
            btn.classList.toggle("btn-cai-outline", !saved);
            btn.innerHTML = saved
              ? '<i class="bi bi-bookmark-fill me-1"></i>Saved'
              : '<i class="bi bi-bookmark me-1"></i>Save Job';
          }
        }
      } catch (_err) {
        form.submit();
      } finally {
        if (btn) btn.disabled = false;
      }
    });
  });

  // Apply Now click visual badge feedback (external link still opens via target="_blank")
  document.querySelectorAll("form.js-apply-form").forEach((form) => {
    form.addEventListener("submit", () => {
      const card = form.closest(".cai-card, .js-job-item");
      const badgeHolder = card ? card.querySelector(".js-apply-status") : null;
      if (badgeHolder && !badgeHolder.textContent.trim()) {
        badgeHolder.innerHTML =
          '<span class="badge bg-info-subtle text-info-emphasis rounded-pill px-2 py-1 ms-1"><i class="bi bi-clock-history me-1"></i>Link Opened (Interested)</span>';
      }
    });
  });

  // Confirm delete actions
  document.querySelectorAll("[data-confirm]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      const msg = btn.getAttribute("data-confirm") || "Are you sure?";
      if (!window.confirm(msg)) {
        e.preventDefault();
      }
    });
  });

  // Auto-fade non-danger flash messages after 6 seconds
  setTimeout(() => {
    document.querySelectorAll(".alert.auto-dismiss").forEach((el) => {
      if (window.bootstrap) {
        const alertInst = bootstrap.Alert.getOrCreateInstance(el);
        alertInst.close();
      }
    });
  }, 6000);
});
