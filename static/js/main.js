
const imageInput = document.getElementById("image");
const preview = document.getElementById("preview");
const previewContainer = document.getElementById("preview-container");
const fileName = document.getElementById("file-name");

let currentPreviewUrl = null;

imageInput.addEventListener("change", function () {
    const file = this.files[0];

    if (currentPreviewUrl) {
        URL.revokeObjectURL(currentPreviewUrl);
        currentPreviewUrl = null;
    }

    if (!file) {
        previewContainer.style.display = "none";
        preview.src = "";
        fileName.textContent = "";
        return;
    }

    if (!["image/jpeg", "image/png"].includes(file.type)) {
        alert("Please select a JPG, JPEG, or PNG image.");
        this.value = "";
        previewContainer.style.display = "none";
        return;
    }

    currentPreviewUrl = URL.createObjectURL(file);
    preview.src = currentPreviewUrl;
    fileName.textContent = file.name;
    previewContainer.style.display = "block";
});