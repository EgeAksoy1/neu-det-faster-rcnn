document.addEventListener("DOMContentLoaded", () => {
    const imageInput = document.getElementById("imageInput");
    const previewWrapper = document.getElementById("previewWrapper");
    const imagePreview = document.getElementById("imagePreview");
    const thresholdRange = document.getElementById("thresholdRange");
    const thresholdValue = document.getElementById("thresholdValue");
    const scanForm = document.getElementById("scanForm");
    const scanSubmitBtn = document.getElementById("scanSubmitBtn");
    const btnText = document.getElementById("btnText");
    const btnSpinner = document.getElementById("btnSpinner");

    // Seçilen görselin anlık önizlemesi
    if (imageInput && previewWrapper && imagePreview) {
        imageInput.addEventListener("change", () => {
            const file = imageInput.files && imageInput.files[0];
            if (!file) {
                previewWrapper.classList.add("d-none");
                return;
            }
            const reader = new FileReader();
            reader.onload = (e) => {
                imagePreview.src = e.target.result;
                previewWrapper.classList.remove("d-none");
            };
            reader.readAsDataURL(file);
        });
    }

    // Güven eşiği göstergesini canlı güncelle
    if (thresholdRange && thresholdValue) {
        thresholdRange.addEventListener("input", () => {
            thresholdValue.textContent = Number(thresholdRange.value).toFixed(2);
        });
    }

    // Çıkarım sürerken çift tıklamayı engelle ve yükleniyor durumu göster
    if (scanForm && scanSubmitBtn) {
        scanForm.addEventListener("submit", () => {
            scanSubmitBtn.disabled = true;
            if (btnText) btnText.textContent = "Inspecting...";
            if (btnSpinner) btnSpinner.classList.remove("d-none");
        });
    }

    // Geçmiş kaydı silme onayı
    document.querySelectorAll(".delete-scan-form").forEach((form) => {
        form.addEventListener("submit", (e) => {
            if (!window.confirm("Delete this scan permanently?")) {
                e.preventDefault();
            }
        });
    });
});