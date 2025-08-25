package com.example.modeltest

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.example.modeltest.ui.theme.ModelTestTheme
import android.content.Context

import android.os.SystemClock

import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.*
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.*

import androidx.compose.ui.platform.LocalContext

import androidx.compose.ui.unit.dp
import com.example.modeltest.ui.theme.ModelTestTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.pytorch.IValue
import org.pytorch.Module
import org.pytorch.Tensor
import java.io.File
import java.io.FileOutputStream
import com.example.modeltest.ui.theme.ModelTestTheme
import androidx.compose.ui.text.input.KeyboardType

import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.*



class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            ModelTestTheme {
                // 用于保存最新的时延显示
                var latencyText by remember { mutableStateOf("尚未测试") }
                var runsText by remember { mutableStateOf("10") }
                var warmupText by remember { mutableStateOf("1") }
                // 获取 Compose 的协程作用域
                val scope = rememberCoroutineScope()
                // 获取 Context
                val context = LocalContext.current


                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    Column(
                        modifier = Modifier
                            .padding(innerPadding)
                            .padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Text(text = "$latencyText", style = MaterialTheme.typography.titleMedium)

                        OutlinedTextField(
                            value = runsText,
                            onValueChange = { runsText = it.filter { ch -> ch.isDigit() } },
                            label = { Text("Runs（次数）") },
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                            singleLine = true,
                            modifier = Modifier.fillMaxWidth()
                        )

                        OutlinedTextField(
                            value = warmupText,
                            onValueChange = { warmupText = it.filter { ch -> ch.isDigit() } },
                            label = { Text("Warm‑up（预热次数）") },
                            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                            singleLine = true,
                            modifier = Modifier.fillMaxWidth()
                        )

                        Button(
                            onClick = {
                                // 解析输入，若为空或解析失败，使用默认值
                                val runs = runsText.toIntOrNull() ?: 50
                                val warmup = warmupText.toIntOrNull() ?: 5

                                scope.launch(Dispatchers.IO) {
                                    val result = runModelTest(context, "emgposer_mobile_cpu.pt", runs, warmup)
                                    withContext(Dispatchers.Main) {
                                        latencyText = result
                                    }
                                }
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(48.dp)
                        ) {
                            Text("测试 PyTorch 模型")
                        }
                    }
                }
            }
        }

    }
}

@Composable
fun Greeting(name: String, modifier: Modifier = Modifier) {
    Text(
        text = "Hello $name!",
        modifier = modifier
    )
}

@Preview(showBackground = true)
@Composable
fun GreetingPreview() {
    ModelTestTheme {
        // 仅作预览
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("平均推理时延：尚未测试")
            OutlinedTextField(value = "50", onValueChange = {}, label = { Text("Runs") })
            OutlinedTextField(value = "5", onValueChange = {}, label = { Text("Warm‑up") })
            Button(onClick = {}) { Text("测试 PyTorch 模型") }
        }
    }
}
/**
 * 将 assets 里的文件拷到 internal storage 并返回真正可读的路径
 */
private fun assetFilePath(context: Context, assetName: String): String {
    val file = File(context.filesDir, assetName)
    if (!file.exists()) {
        context.assets.open(assetName).use { input ->
            FileOutputStream(file).use { output ->
                input.copyTo(output)
            }
        }
    }
    return file.absolutePath
}

/**
 * 在 IO 线程执行模型加载 & 推理，返回格式化后的平均时延字符串（ms）
 */
private fun runModelTest(
    context: Context,
    assetModelName: String,
    runs: Int,
    warmup: Int
): String {
    // 1. 拷贝并加载模型
    val modelPath = assetFilePath(context, assetModelName)
    val module = Module.load(modelPath)
    // module.setNumThreads(4) // 可根据需要调整

    // 2. 构造示例输入：batch Tensor
    val seqLen = 600L              // 序列长度
    val featureDim = 64L           // 特征维度 = n_imu + n_press
    val shape = longArrayOf(1, seqLen, featureDim)
    val numel = (1 * seqLen * featureDim).toInt()
    val inputArray = FloatArray(numel) { 0.5f }
    val batchTensor = Tensor.fromBlob(inputArray, shape)

    //    torch.tensor([seqLen]) 在 Kotlin 里等价：
    val lengthsTensor = Tensor.fromBlob(longArrayOf(seqLen), longArrayOf(1))
    // ────────────────────────────────────────────────────────────────────
    // 3. warm‑up
    repeat(warmup) {
        module.forward(
            IValue.from(batchTensor),
            IValue.from(lengthsTensor)
        )
    }

    // 4. 正式测时

    val startNs = SystemClock.elapsedRealtimeNanos()
    repeat(runs) {
        module.forward(
            IValue.from(batchTensor),
            IValue.from(lengthsTensor)
        )
    }
    val endNs = SystemClock.elapsedRealtimeNanos()


    // 5. 计算平均时延（ms）
    val avgMs = (endNs - startNs) / runs / 1_000_000.0

    // 5. 最后再跑一次，拿到输出 IValue（Tuple of 3 tensors）
    val outputIValue = module.forward(
        IValue.from(batchTensor),
        IValue.from(lengthsTensor)
    )
    val outputs = outputIValue.toTuple()        // IValue[] of length 3
    val poseT  = outputs[0].toTensor()
    val jointT = outputs[1].toTensor()
    val emgT   = outputs[2].toTensor()
    // 6. 拆 shape + preview
    fun tensorInfo(t: Tensor, previewCount: Int = 5): String {
        val shapeStr = t.shape().joinToString(prefix = "[", separator = ",", postfix = "]")
        val data = t.dataAsFloatArray
        val preview = data.take(previewCount)
            .joinToString(prefix = "[", separator = ", ", postfix = if (data.size > previewCount) ", ...]" else "]")
        return "$shapeStr → $preview"
    }
    val poseInfo  = tensorInfo(poseT)
    val jointInfo = tensorInfo(jointT)
    val emgInfo   = tensorInfo(emgT)


// 正确输出inputTensor的维数
    // 6. 串出 inputTensor 的维度
    val batchShapeStr = batchTensor.shape().joinToString(prefix = "[", separator = ",", postfix = "]")
    val lengthsShapeStr = lengthsTensor.shape().joinToString(prefix = "[", separator = ",", postfix = "]")



    // 只取前几个元素做预览（防止过长）
    val batchData = batchTensor.dataAsFloatArray
    val lengthsData = lengthsTensor.dataAsLongArray
    val batchPreview = batchData.take(5).joinToString(prefix = "[", separator = ", ", postfix = if (batchData.size > 10) ", ...]" else "]")
    val lengthsPreview = lengthsData.joinToString(prefix = "[", separator = ", ", postfix = "]")



    val dimensionsStr = "    test_input shape: $batchShapeStr\n"+
            "    test_input preview: $batchPreview\n"+
            "    test_lengths shape: $lengthsShapeStr\n"+
            "    test_lengths: $lengthsPreview"

    // 7. 拼总返回
    return """
        Model: $assetModelName
        inputs: $dimensionsStr
        outputs:
          pose:  $poseInfo
          joint: $jointInfo
          emg:   $emgInfo
        
        avg latency: ${"%.2f".format(avgMs)} ms
        runs=$runs, warmup=$warmup
    """.trimIndent()
}