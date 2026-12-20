# 相关资料

[Nanogpt的Github仓库链接](https://github.com/karpathy/nanoGPT)



学习链接推荐（推荐第一个B站视频，这个使Nanogpt的作者自己进行的项目讲解！！！）：

[【自制中英字幕】【Andrej Karpathy】让我们从头开始，在代码中构建GPT_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1QY4y1o7ur/?vd_source=e1ce38727d77aa0b8bdfa4293878d29f)

[XPlaza 信创开源广场 - 中国人自己的信创开源代码仓库，开发者社区](https://www.xplaza.cn/cfcys/nanogpt-tutorial-cn)

[NanoGPT 教程及训练推理 - TechOdyssey](https://www.tech-odyssey.cn/2024/09/04/AI/NanoGPT/)

[nanoGPT 源码解析：GPT-2 训练、微调及推理 | Z'Blog](https://figuremout.github.io/posts/nanogpt_explained/)

[【LLM训练系列】NanoGPT源码详解和中文GPT训练实践-CSDN博客](https://blog.csdn.net/SHIDACSDN/article/details/141538255)









# 实验步骤参考



## 实验环境配置



### 最简单的方法（不使用compile进行训练加速）

##### 安装Anaconda3

因为直接安装python库到本地会打乱本地的python环境，所以一般使用安装conda后，配置虚拟环境，以免直接安装python库到本地！！！

（进阶一些的方法就是使用UV配置，但是这里就不给资料了，有兴趣的可以接触一下）



资料参考：

[【2025.05】Anaconda新手安装+配置+环境创建（Windows篇）_anaconda安装教程-CSDN博客](https://blog.csdn.net/lu8000/article/details/148083990)

[【2025年超详细】Anaconda安装配置一站式指南（附安装包+图文教程+疑难解答） - 知乎](https://zhuanlan.zhihu.com/p/1896337220048228723)

[【2025年最新】Anaconda3的安装配置及使用教程(超详细)，从零基础入门到精通，看完这一篇就够了（附安装包）-CSDN博客](https://blog.csdn.net/logic1001/article/details/144931692)

[Anaconda安装教程（2025年保姆级超详解）【附安装包+环境玩转指南】 - 知乎](https://zhuanlan.zhihu.com/p/1896552549621936802)



（这里推荐安装第一个参考链接进行Anaconda3的安装以及虚拟环境的配置）





##### 配置虚拟环境



- 进入到命令行（终端）中



- 首先创建一个虚拟环境

```python
conda create -n [环境名称-可自定义] python=[安装的版本号]
```



- 然后激活虚拟环境

```python
conda activate [所创建的环境名称]
```



- 之后下载实验所需的python库

附件中有requirements.txt文件，可以直接使用，但是注意：windows电脑下所安装的 torch 默认下载的是CPU版本的，而不是CUDA版本的，所以还需要进一步处理。



先通过设备管理器（Windows 系统）查询自己电脑是否有独显。

1. 按下 “Win+R” 键，打开 “运行” 对话框，输入 “devmgmt.msc” 并回车，打开设备管理器。
2. 在设备管理器列表中，找到 “显示适配器” 选项并点击展开。如果这里有列出类似 “NVIDIA GeForce”（代表英伟达系列显卡）、“AMD Radeon”（代表 AMD 系列显卡）等非集成显卡的名称，那么说明电脑有安装独显。要是只显示像 “Intel HD Graphics” 等带有 “Intel” 字样的显卡名称，通常就是只有集成显卡，没有独显。

(例如：我的电脑有一张3090显卡)

![image-20250529193501991](nanogpt实验资料与设置.assets/image-20250529193501991.png)



在有独显的情况下，再查询自己电脑的CUDA版本。

打开自己电脑端的终端（命令提示符），输入下述指令即可查询。

```python
nvidia-smi
```

例如：当前我的电脑端的CUDA版本为12.7

![image-20250529194047583](nanogpt实验资料与设置.assets/image-20250529194047583.png)



之后，去到[pytorch的官网](https://pytorch.org/get-started/locally/)，查询下载torch的指令，注意，这里的下载CUDA版本最好不要超过自己电脑CUDA的版本（超过了的话可能会报错，但是也可能不会报错，但是下载低于本地版本一定是不报错的！！！）。例如，对于我而言有：

![image-20250529194301220](nanogpt实验资料与设置.assets/image-20250529194301220.png)



最后，将requirements.txt文件中的第一行的 “torch” 给删除，再执行下述命令，即可完成环境配置！

```python
#进入到requirements.txt文件路径下，再执行下述命令
pip install -r requirements.txt
```







### 复杂一些的方法（使用compile进行训练加速）

（注意：如果不使用compile功能进行加速模型训练的话，需要将训练脚本文件中的**compile = True**设置为：**compile = False**）

（另外注意：下述有些过程可能需要 “科学上网” 。）

compile进行训练加速是需要在Ubuntu系统中才可使用的，所以首选是配置双系统环境。但是该方法有风险，容易将电脑搞崩溃，不推荐无经验同学尝试。**（网上的教程也是真假参半的，有些教程并不完全正确）**



第二种方法可以配置Docker镜像。该方法较为简单，在Windows和MacOS系统均可采用该方法配置。


##### 下载Docker - 对于windows系统

可以参考下述资料进行配置：

[【Docker】Windows11操作系统下安装、使用Docker保姆级教程-CSDN博客](https://blog.csdn.net/2501_90250771/article/details/145242722)



- 进入[Docker官网](https://www.docker.com/)

![image-20250526192813671](nanogpt实验资料与设置.assets/image-20250526192813671.png)

- 启动Microsoft Hyper-V

在电脑上打开“控制面板”->“程序”-> “启动或关闭Windows功能”。并勾选`Hype-V`功能、WIndows虚拟机监控程序平台和适用于Linux的WIndows子系统。

![image-20250526193042385](nanogpt实验资料与设置.assets/image-20250526193042385.png)

![image-20250526193141197](nanogpt实验资料与设置.assets/image-20250526193141197.png)

![image-20250526193330667](nanogpt实验资料与设置.assets/image-20250526193330667.png)

- 安装Docker

在Windows上安装Docker桌面版,双击下载好的.exe格式文件，然后按照步骤走即可

![image-20250526193457821](nanogpt实验资料与设置.assets/image-20250526193457821.png)

这里我已经安装完成了，所以显示后续安装流程省略。（可以参考网上其他资料）

- 验证安装

可以在cmd（命令提示符）中执行下述指令：

```
docker --version
```

正常显示如下：

![image-20250526193945954](nanogpt实验资料与设置.assets/image-20250526193945954.png)

至此就可以在windows上开始Docker之路啦!



##### 下载Docker - 对于MacOS系统

由于本人没有MacOS系统电脑，所以无法演示安装流程。可参考下述资料：

[MacOS Docker 安装 | 菜鸟教程](https://www.runoob.com/docker/macos-docker-install.html)

[MacOS系统安装Docker（非常详细）从零基础入门到精通，看完这一篇就够了_mac安装docker_mac docker-CSDN博客](https://blog.csdn.net/2501_90249219/article/details/145218755)

[MacOS上Docker安装全攻略：揭秘最佳安装路径与优化技巧 - 云原生实践](https://www.oryoy.com/news/macos-shang-docker-an-zhuang-quan-gong-lve-jie-mi-zui-jia-an-zhuang-lu-jing-yu-you-hua-ji-qiao.html)



……

还可以参考其他网络教程



注：

后续配置镜像时默认将镜像文件保存到C盘中，所以我们最好需要修改Docker镜像文件的保存路径。

在D盘或者其他盘中创建一个文件夹Docker，然后在按照下述流程进行修改镜像文件的保存路径。
修改后需要下述的第四步进行重启Docker软件后生效！（这里有些同学在后续的Docker运行中会报错，一般只需要修改一下所放置镜像文件的文件夹的权限即可。把所有可以给的权限全部给该文件夹！！！）

![image-20250528115255960](nanogpt实验资料与设置.assets/image-20250528115255960.png)



##### 配置Docker镜像（环境）

正确安装好Docker后可以直接在终端中配置Docker镜像（环境）



如Nanogpt-Docker文件夹所示，关键文件为：Dockerfile文件，其中为后续依次搭建Docker镜像的指令。可以使用文本文件格式对齐进行打开编辑，当前Dockerfile文件的运行指令如下：

```python
FROM nvidia/cuda:12.6.2-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHON_VERSION=3.12.7
ENV PATH=/usr/local/bin:$PATH

RUN apt update && apt install -y --no-install-recommends build-essential libssl-dev zlib1g-dev \
    libbz2-dev libreadline-dev libsqlite3-dev curl git libncursesw5-dev xz-utils tk-dev libxml2-dev \
    libxmlsec1-dev libffi-dev liblzma-dev libgl1\
    && apt clean && rm -rf /var/lib/apt/lists/*

RUN curl -O https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz && \
    tar -xzf Python-${PYTHON_VERSION}.tgz && \
    cd Python-${PYTHON_VERSION} && \
    ./configure --enable-optimizations && \
    make -j$(nproc) && \
    make altinstall && \
    cd .. && \
    rm -rf Python-${PYTHON_VERSION} Python-${PYTHON_VERSION}.tgz

RUN ln -s /usr/local/bin/python3.12 /usr/local/bin/python && \
    ln -s /usr/local/bin/pip3.12 /usr/local/bin/pip

COPY requirements.txt /env_pytorch/requirements.txt
WORKDIR /env_pytorch

RUN python -m pip install --upgrade pip

CMD ["bash"]
ENTRYPOINT []
```



然后，在终端打开Nanogpt-Docker文件夹，运行下述指令即可开启Docker镜像配置。（这里可能第一次需要等待较长时间）

```python
#sudo docker build -t [name] .

#例如：
sudo docker build -t nanogpt .
```



最后查看是否配置成功。打开Docker desktop软件，查看首页的Build中，配置的镜像是否显示打勾，即可判断是否正确配置镜像。

![image-20250528113022825](nanogpt实验资料与设置.assets/image-20250528113022825.png)



## 编辑器选择与下载



python项目的编辑器推荐选择pycharm和vscode，其中vscode配置Docker镜像相较之下更加简单，同时当前使用比较广泛且免费，所以下述以vscode为主！！！

如果使用vscode或者pycharm社区版作为编辑器，可以跳过下述学生认证的过程，可以直接开始实验！！！



vscode下载的网上资料可以参考：

[VSCode Windows 安装 | 菜鸟教程](https://www.runoob.com/vscode/vscode-windows-install.html)

[2025年 VSCode 安装下载教程（Mac & Windows & Linux），图文详细指南](https://apifox.com/apiskills/install-vscode/)

[VSCode下载安装（保姆级--一步到胃） - 知乎](https://zhuanlan.zhihu.com/p/702423541)





pycharm下载的网上资料可以参考：

(最好是下载专业版的，社区版的也可以，但是学生认证之后可以免费使用专业版的)

[【详细步骤】2025最新超详细Pycharm安装配置完整版教程_pycharm配置-CSDN博客](https://blog.csdn.net/2301_78217634/article/details/147516979)

[PyCharm 2025专业版安装教程：从下载到运行的全流程解析 - 知乎](https://zhuanlan.zhihu.com/p/1892586724569375702)

[手把手教你安装PyCharm 2025：开发者的Python IDE配置全流程+避坑指南-阿里云开发者社区](https://developer.aliyun.com/article/1660074)



pycharm学生认证网上资料参考：

[【Jetbrains全家桶】PyCharm等专业版学生用户申请详细教程_pycharm学生认证-CSDN博客](https://blog.csdn.net/Little_Carter/article/details/131095862)

[pycharm专业版的免费使用（学生认证）以及pycharm的安装_pycharm学生认证-CSDN博客](https://blog.csdn.net/Colorkiller86/article/details/135457683)

[pycharm专业版免费使用方法【学生与教师认证】_pycharm申请学生账号-CSDN博客](https://blog.csdn.net/muhuazuishuai/article/details/129408440)

[学生如何免费使用Pycharm（专业版）-学生认证教程_北邮能用pycharm教育激活吗-CSDN博客](https://blog.csdn.net/sinat_38682860/article/details/126412924)

[JetBrains 学生认证教程（Pycharm，IDEA… 等学生认证教程）_jetbrains学生认证-CSDN博客](https://blog.csdn.net/qq_36667170/article/details/79905198)

（注：好像南开等中国学校被拉进黑名单了（不一定），可以使用github学生认证之后，直接进行pycharm学生认证，两个是互通的）





附：github学生认证网上资料参考（大概需要一周左右的申请时间，所以首选 vscode）：

[GitHub学生认证（最全）2025年5月21日最新版 - 知乎](https://zhuanlan.zhihu.com/p/1908643143429129800)

[2025年最新GitHub学生认证中文教程_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1JrrmY1E4W/?vd_source=ab20eaac41f218d73aec6868fd9800fb)

[JimmyLing233/Github-Student-Certification-Guide: Github学生认证及学生包申请指南](https://github.com/JimmyLing233/Github-Student-Certification-Guide)

[GitHub学生认证申请_copilot学生认证-CSDN博客](https://blog.csdn.net/2401_87620764/article/details/145665803)

[学生党白嫖 VScode 的最强 ai 插件 copilot：github 学生认证详细教程学生们看过来！这里有超实用的 - 掘金](https://juejin.cn/post/7448942086668025908)





## 在vscode中使用Docker(可选)



首先需要在vscode软件中下载插件：

Docker

Remote - SSH

Remote - Explorer



然后，在python项目文件中创建一个文件夹“.devcontainer”(注意，文件夹前面有一个 '.' )

在该文件夹中创建一个devcontainer.json文件

其中写入：

```json
{

  "name": "nanogpt",

  "image": "nanogpt",

  "runArgs": [

       "--gpus",

       "all",

       "--shm-size=16g"

     ],

  "mounts": [

     "source=C:\\Users\\lijr\\Desktop\\Adam_draw,target=/sharedir,type=bind"]

}
```

**上述代码中的name、image可以设置为镜像文件的名称，mounts中的路径为python项目的绝对路径，所以上述json文件需要根据自己的进行相应的修改。**



之后，使用vscode编辑器打开python项目文件，并且其后选择  “在容器中重新打开”  即可进入到Docker镜像文件中。

![image-20250528120917539](nanogpt实验资料与设置.assets/image-20250528120917539.png)



最后打开vscode软件的终端，执行附件文件中的 requirements.txt，按照相关的python库，即所有实验环境配置成功

```python
pip install -r requirements.txt
```







## 数据集下载

可以直接执行Github仓库中的文件prepare.py，下载并处理openwebtext数据集：

```python
python data/openwebtext/prepare.py
```

注：该脚本使用 Hugging Face 的 datasets 库下载 openwebtext 数据集，将数据集分割为训练集和验证集，并使用使用 tiktoken 对文本进行分词编码，最后将编码后的数据保存为二进制文件，生成的 train.bin (约 17GB) 和 val.bin (约 8.5MB)。





## 预训练Nanogpt-124M

可以选择使用附件文件夹下的训练代码，也可以使用Github仓库中的训练代码进行训练。

其中，预训练Nanogpt-124M的最佳超参数设置为：

| 优化器                           | AdamW         |
| -------------------------------- | ------------- |
| 序列长度                         | 1024          |
| 批量大小                         | 480           |
| 梯度裁剪                         | 1.0           |
| 训练步数                         | 100,000       |
| 预热步数（学习率调度、余璇衰减） | 2000          |
| 最大学习率                       | 6e-4          |
| 最小学习率                       | 3e-5          |
| 权重衰减                         | 1e-1          |
| beta                             | （0.9，0.95） |



注：对于单卡GPU来说，显存一般较小，所以我们可以使用一些显存节省的技术来进行训练。
例如：**梯度累计技术**。对于24GB的显卡来说，我们可以使用下述超参数来进行训练。

```python
gradient_accumulation_steps = 20  # 适合124M模型的梯度累积步骤
batch_size = 24  # 针对24GB显存优化的批量大小
```





实验过程及结果，我们可以登入网页端的 **wandb** 进行实时查看训练情况！！！
还可以从wandb网页下载训练过程的csv文件，再进行二次画图！！！





# 其他技巧推荐

可以给自己的VSCode安装Copilot插件，同时进行github学生认证，可以申请一年的免费使用额度！

一般的代码报错，都可以通过与Copilot对话解决！！！
