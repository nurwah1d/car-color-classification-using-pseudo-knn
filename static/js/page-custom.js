$(document).ready(function () {
  $('#tabel-data-uji').DataTable({
    "searching": false,
  });

  // Validasi parameter pengujian
  var valSplit = document.getElementById("split_ratio_input");
  var valK = document.getElementById("k_input");
  var btnSubmit = document.getElementById("btn-start-pengujian");

  var fbSplit = document.getElementById("fbSplit");
  var fbK = document.getElementById("fbK");

  const msgError = "Masukkan nilai yang valid."

  valSplit.onkeyup = function () {
    console.log(valSplit.value);
    if (valSplit.value > 0.1 && valSplit.value <= 0.95) {
      valSplit.classList.remove("is-invalid");
      btnSubmit.removeAttribute("disabled");
    } else {
      valSplit.classList.add("is-invalid");
      fbSplit.innerText = "Nilai split ratio: 0.1-0.95";
      btnSubmit.disabled = true;
    }
  };
  valK.onkeyup = function () {
    console.log(parseInt(valK.value));
    if (valK.value >= 2) {
      var nilai = Number(valK.value);
      if (Number.isInteger(nilai)) {
        valK.classList.remove("is-invalid");
        btnSubmit.removeAttribute("disabled");
      } else {
        valK.classList.add("is-invalid");
        fbK.innerText = "Nilai k harus bilangan asli";
        btnSubmit.disabled = true;
      }
    } else {
      valK.classList.add("is-invalid");
      fbK.innerText = "Masukkan nilai yang valid";
      btnSubmit.disabled = true;
    }
  };

});