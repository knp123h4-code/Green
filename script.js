import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";

// GreenLens: 사진 속 쓰레기를 분류하고 분리배출 방법을 안내합니다.
const photoInput = document.getElementById("photo");
const preview = document.getElementById("preview");
const previewPlaceholder = document.getElementById("preview-placeholder");
const analyzeButton = document.getElementById("analyze");
const resultBox = document.getElementById("result");
const statusText = document.getElementById("status");

let classifierPromise = null;
let selectedImageUrl = null;

const wasteInfo = {
  "투명 페트병": {
    category: "재활용",
    steps: ["내용물을 비우고 물로 헹굽니다.", "라벨을 제거합니다.", "가능하면 찌그러뜨린 뒤 뚜껑을 닫아 투명 페트병 전용 수거함에 배출합니다."]
  },
  "알루미늄 캔": {
    category: "재활용",
    steps: ["내용물을 비우고 헹굽니다.", "가능하면 부피를 줄여 캔류 수거함에 배출합니다."]
  },
  "유리병": {
    category: "재활용",
    steps: ["내용물을 비우고 헹굽니다.", "뚜껑과 재질이 다른 부분은 분리해 배출합니다.", "깨진 유리는 재활용 수거함에 넣지 말고 지역 기준에 따라 안전하게 배출합니다."]
  },
  "종이·상자": {
    category: "재활용",
    steps: ["테이프와 비닐 등 다른 재질을 제거합니다.", "젖거나 음식물이 묻지 않은 종이를 접거나 묶어 종이류로 배출합니다."]
  },
  "비닐": {
    category: "재활용 가능 품목",
    steps: ["내용물을 비우고 이물질을 제거합니다.", "깨끗하고 마른 비닐류를 모아 배출합니다."]
  },
  "종이컵": {
    category: "지역 기준 확인",
    steps: ["내용물을 비우고 헹굽니다.", "종이컵 전용 수거함이 있는지 확인합니다. 코팅 여부와 지역 기준에 따라 일반쓰레기로 배출해야 할 수 있습니다."]
  },
  "플라스틱 컵·용기": {
    category: "재활용 가능 품목",
    steps: ["내용물을 비우고 헹굽니다.", "뚜껑·빨대 등 다른 재질은 분리합니다.", "재질 표시와 지역 배출 기준을 확인합니다."]
  },
  "닭뼈·고기뼈·생선뼈": {
    category: "일반쓰레기",
    steps: ["뼈는 음식물쓰레기가 아닌 일반쓰레기로 배출하는 것이 일반적입니다.", "지역별 세부 기준을 확인하고 종량제봉투에 배출합니다."]
  },
  "음식물쓰레기": {
    category: "음식물쓰레기",
    steps: ["물기를 최대한 제거합니다.", "뼈, 조개껍데기, 딱딱한 씨앗 등 음식물쓰레기가 아닌 것은 분리합니다.", "지역 음식물쓰레기 배출 기준에 맞게 배출합니다."]
  },
  "달걀껍데기": {
    category: "일반쓰레기",
    steps: ["달걀껍데기는 일반적으로 음식물쓰레기가 아닌 일반쓰레기로 배출합니다.", "지역별 배출 기준을 확인합니다."]
  },
  "스티로폼": {
    category: "재활용 가능 품목",
    steps: ["테이프와 스티커를 제거합니다.", "음식물 등 이물질을 깨끗하게 제거한 뒤 배출합니다.", "오염이 심한 경우 지역 기준에 따라 일반쓰레기로 배출합니다."]
  },
  "사용한 휴지": {
    category: "일반쓰레기",
    steps: ["사용한 휴지는 재활용 종이가 아니므로 일반쓰레기로 배출합니다."]
  },
  "혼합 일반쓰레기": {
    category: "일반쓰레기",
    steps: ["재활용이 어려운 혼합 폐기물은 일반쓰레기로 배출합니다.", "분리 가능한 재질이 있다면 먼저 분리합니다."]
  }
};

const labels = [
  { label: "투명 페트병", prompt: "an empty clear plastic PET drink bottle" },
  { label: "알루미늄 캔", prompt: "an empty aluminum beverage can" },
  { label: "유리병", prompt: "a glass bottle" },
  { label: "종이·상자", prompt: "a cardboard box or clean paper" },
  { label: "비닐", prompt: "a clean plastic shopping bag or plastic film" },
  { label: "종이컵", prompt: "a disposable paper cup" },
  { label: "플라스틱 컵·용기", prompt: "a disposable plastic cup or plastic food container" },
  { label: "닭뼈·고기뼈·생선뼈", prompt: "chicken bones, meat bones, or fish bones left after a meal" },
  { label: "음식물쓰레기", prompt: "food scraps, leftover cooked food, or vegetable scraps" },
  { label: "음식물쓰레기", prompt: "fruit peels or a banana peel" },
  { label: "달걀껍데기", prompt: "empty eggshells" },
  { label: "스티로폼", prompt: "a styrofoam food container" },
  { label: "사용한 휴지", prompt: "a used tissue or dirty paper towel" },
  { label: "혼합 일반쓰레기", prompt: "mixed household garbage that cannot be recycled" }
];

function setStatus(message) {
  statusText.textContent = message;
}

function showMessage(title, message, notice = "") {
  resultBox.innerHTML = `
    <h2>분석 결과</h2>
    <h3>${title}</h3>
    <p>${message}</p>
    ${notice ? `<p class="notice">${notice}</p>` : ""}
  `;
}

async function getClassifier() {
  if (!classifierPromise) {
    setStatus("AI 모델을 처음 불러오는 중입니다. 인터넷 연결에 따라 시간이 걸릴 수 있어요.");
    classifierPromise = pipeline(
      "zero-shot-image-classification",
      "Xenova/clip-vit-base-patch32",
      {
        dtype: "q8",
        progress_callback: (progress) => {
          if (progress && progress.status === "progress" && progress.total) {
            const percent = Math.round((progress.loaded / progress.total) * 100);
            setStatus(`AI 모델 다운로드 중... ${percent}%`);
          } else if (progress && progress.status === "done") {
            setStatus("AI 모델 준비 완료!");
          }
        }
      }
    );
  }
  return classifierPromise;
}

photoInput.addEventListener("change", () => {
  const file = photoInput.files && photoInput.files[0];

  if (!file) {
    analyzeButton.disabled = true;
    preview.hidden = true;
    previewPlaceholder.hidden = false;
    setStatus("사진을 선택해 주세요.");
    return;
  }

  if (!file.type.startsWith("image/")) {
    showMessage("이미지 파일이 아닙니다.", "JPG, PNG 등 사진 파일을 선택해 주세요.");
    photoInput.value = "";
    analyzeButton.disabled = true;
    return;
  }

  if (selectedImageUrl) URL.revokeObjectURL(selectedImageUrl);
  selectedImageUrl = URL.createObjectURL(file);

  preview.src = selectedImageUrl;
  preview.hidden = false;
  previewPlaceholder.hidden = true;
  analyzeButton.disabled = false;
  setStatus("사진이 선택됐어요. 분석 버튼을 눌러 주세요.");
  showMessage("사진 선택 완료", "AI 분석 버튼을 누르면 분리배출 방법을 알려드릴게요.");
});

analyzeButton.addEventListener("click", async () => {
  if (!selectedImageUrl) {
    setStatus("먼저 사진을 선택해 주세요.");
    return;
  }

  analyzeButton.disabled = true;
  analyzeButton.textContent = "분석 중...";
  showMessage("분석 중입니다", "사진을 AI가 확인하고 있어요. 잠시 기다려 주세요.");

  try {
    const classifier = await getClassifier();
    setStatus("사진을 분석하고 있습니다...");

    const results = await classifier(selectedImageUrl, labels.map(item => item.prompt));
    if (!results || results.length === 0) {
      throw new Error("분석 결과를 받지 못했습니다.");
    }

    const best = results[0];
    const matched = labels.find(item => item.prompt === best.label);
    const score = Number(best.score || 0);
    const displayName = matched ? matched.label : "분류 결과";

    // CLIP 점수는 정확도가 아니라 후보 문장 사이의 상대적인 유사도입니다.
    // 낮은 점수일 때는 억지로 품목을 단정하지 않습니다.
    if (score < 0.20) {
      showMessage(
        "정확하게 판단하기 어려워요",
        `가장 비슷한 항목은 '${displayName}'이지만 확신하기 어렵습니다.`,
        "사진을 더 밝고 선명하게 찍거나 물체 하나만 나오도록 촬영해 다시 시도해 주세요. 실제 배출 방법은 지역 기준도 확인해 주세요."
      );
      setStatus("분석이 끝났지만 결과가 불확실합니다.");
      return;
    }

    const info = wasteInfo[displayName] || wasteInfo["혼합 일반쓰레기"];
    const steps = info.steps.map(step => `<li>${step}</li>`).join("");

    resultBox.innerHTML = `
      <h2>분석 결과</h2>
      <p class="kind">${displayName}</p>
      <p><strong>분류:</strong> ${info.category}</p>
      <h3>분리배출 방법</h3>
      <ol>${steps}</ol>
      <p class="notice">AI가 사진을 바탕으로 추정한 결과입니다. 품목을 잘못 인식할 수 있으므로 지자체의 실제 배출 기준을 확인해 주세요.</p>
    `;
    setStatus("분석이 완료됐어요!");
  } catch (error) {
    console.error("GreenLens 분석 오류:", error);
    showMessage(
      "분석 중 문제가 발생했어요",
      "인터넷 연결을 확인하고 잠시 후 다시 시도해 주세요.",
      "학교나 공용 네트워크에서 모델 파일 다운로드가 차단되면 AI 분석이 작동하지 않을 수 있습니다."
    );
    setStatus("오류가 발생했습니다.");
  } finally {
    analyzeButton.disabled = !photoInput.files || !photoInput.files[0];
    analyzeButton.textContent = "AI로 분리배출 방법 알아보기";
  }
});
