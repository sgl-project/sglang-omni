#include "postprocess.hpp"
#include <iostream>
#include <vector>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": "   \
                << #cond << "\n";                                              \
      return 1;                                                                \
    }                                                                          \
  } while (0)

struct Case {
  std::string in;
  std::string expected;
};

int main() {
  std::vector<Case> cases = {
      {"直到公元一千一百年左右", "直到公元1100年左右"},
      {"山羊似乎是一万年前左右驯养的", "山羊似乎是1万年前左右驯养的"},
      {"总计三十三万人中只有六千人感染", "总计33万人中只有6000人感染"},
      {"大桥预计将于二零一七年九月全面投入使用",
       "大桥预计将于2017年9月全面投入使用"},
      {"一九四零年八月十五日攻入法国", "1940年8月15日攻入法国"},
      {"六点半到七点半之间发车", "06:30到07:30之间发车"},
      {"四零三路公交车", "403路公交车"},
      {"比分达到六比六", "比分达到6-6"},
      {"一个人一直在这里， 抢七大战， 大四上学期",
       "一个人一直在这里，抢七大战，大四上学期"},
      {"百分之二十点五的增长", "20.5%的增长"},
      {"六英寸的降雨量", "6英寸的降雨量"},
      {"例如， 北卡罗来纳州 网站每年都会重新设计",
       "例如，北卡罗来纳州 网站每年都会重新设计"},
      {"联邦调查局 F B I 与 F T I R 监测二零零五财年六点五级地震",
       "联邦调查局 FBI 与 FTIR 监测2005财年6.5级地震"},
  };
  int fail = 0;
  for (const auto &c : cases) {
    std::string got = cpu_asr::SmartPostprocess(c.in);
    if (got != c.expected) {
      std::cerr << "FAIL: in=[" << c.in << "] got=[" << got << "] expected=["
                << c.expected << "]\n";
      ++fail;
    }
  }
  CHECK(cpu_asr::SmartJoinChunks({"例如，北京", "今天天气不错"}) ==
        "例如，北京今天天气不错");
  CHECK(cpu_asr::SmartJoinChunks({"Hello world", "Next sentence"}) ==
        "Hello world Next sentence");
  CHECK(cpu_asr::SmartJoinChunks({"使用", "TensorRT"}) == "使用 TensorRT");
  CHECK(cpu_asr::SmartJoinChunks({
            "and fretting each other.",
            "instead of pulling this way and fretting each other to death",
        }) == "and fretting each other. instead of pulling this way and "
              "fretting each other to death");
  CHECK(cpu_asr::SmartJoinChunks(
            {
                "instead of pulling this way and that way and fretting each "
                "other.",
                "instead of pulling this way and that way and fretting each "
                "other to death",
            },
            {false, true}) ==
        "instead of pulling this way and that way and fretting each "
        "other. to death");
  CHECK(cpu_asr::SmartJoinChunks(
            {"中国的古代的不同时期各有特点", "期各有特点还有很多王朝"},
            {false, true}) == "中国的古代的不同时期各有特点还有很多王朝");
  CHECK(cpu_asr::SmartJoinChunks(
            {"先讲一下 Python 怎么安装", "Docker 怎么安装，然后配置环境"}) ==
        "先讲一下 Python 怎么安装 Docker 怎么安装，然后配置环境");
  CHECK(cpu_asr::SmartJoinChunks(
            {"中国的古代的不同时期各有特点", "期各有特点还有很多王朝"},
            {false, false}) ==
        "中国的古代的不同时期各有特点期各有特点还有很多王朝");
  CHECK(cpu_asr::SmartJoinChunks({"no no no no no"}) == "no no no no no");
  CHECK(
      cpu_asr::SmartJoinChunks({"She heard V. V. V. V. V. V. V. Montmartre"}) ==
      "She heard V. Montmartre");
  if (fail != 0)
    return 1;
  std::cout << "ALL_POSTPROCESS_CPP_TESTS_PASSED (" << cases.size()
            << " + 10)\n";
  return 0;
}
