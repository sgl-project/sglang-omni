"use strict";

const CITIES = {
  en: [
    ["Austin", "AUS", "Texas"], ["Boise", "BOI", "Idaho"], ["Boston", "BOS", "Massachusetts"], ["Chicago", "ORD", "Illinois"],
    ["Denver", "DEN", "Colorado"], ["Portland", "PDX", "Oregon"], ["Portland", "PWM", "Maine"], ["San Antonio", "SAT", "Texas"],
    ["San Diego", "SAN", "California"], ["San Francisco", "SFO", "California"], ["San Jose", "SJC", "California"], ["Seattle", "SEA", "Washington"],
  ],
  zh: [
    ["北海", "BHY", "广西", "beihai"], ["杭州", "HGH", "浙江", "hangzhou"], ["贵阳", "KWE", "贵州", "guiyang"], ["昆明", "KMG", "云南", "kunming"],
    ["兰州", "LHW", "甘肃", "lanzhou"], ["南昌", "KHN", "江西", "nanchang"], ["南京", "NKG", "江苏", "nanjing"], ["南宁", "NNG", "广西", "nanning"],
    ["青岛", "TAO", "山东", "qingdao"], ["厦门", "XMN", "福建", "xiamen"], ["西安", "XIY", "陕西", "xian"], ["长沙", "CSX", "湖南", "changsha"],
  ],
};

const leg = (departs, arrives, minutes, stops) => ({departs, arrives, minutes, stops});

const flight = (id, airline, out, back, round, single) => ({id, airline, out, back, round, single});

const FLIGHTS = {
  en: [
    flight("NV410", "Norvane Air", leg("8:05 AM", "11:38 AM", 393, 0), leg("12:20 PM", "8:41 PM", 321, 0), 271, 142),
    flight("OS088", "Ostrea Air", leg("6:15 AM", "12:52 PM", 577, 1), leg("9:10 AM", "8:35 PM", 505, 1), 214, 109),
    flight("VM231", "Velmora", leg("10:40 AM", "2:11 PM", 391, 0), leg("7:55 AM", "4:12 PM", 317, 0), 305, 161),
    flight("QN517", "Quillon Airways", leg("7:30 AM", "1:46 PM", 556, 1), leg("1:35 PM", "9:58 PM", 323, 0), 246, 118),
    flight("VM239", "Velmora", leg("5:25 PM", "9:02 PM", 397, 0), leg("6:40 AM", "6:05 PM", 505, 1), 229, 127),
    flight("OS094", "Ostrea Air", leg("1:15 PM", "4:49 PM", 394, 0), leg("3:05 PM", "11:24 PM", 319, 0), 342, 180),
    flight("QN533", "Quillon Airways", leg("7:10 PM", "10:44 PM", 394, 0), leg("10:15 PM", "6:36 AM", 321, 0), 268, 139),
    flight("NV428", "Norvane Air", leg("5:50 AM", "3:20 PM", 750, 2), leg("6:30 AM", "8:15 PM", 645, 2), 197, 98),
    flight("QN541", "Quillon Airways", leg("11:55 AM", "6:31 PM", 576, 1), leg("8:20 AM", "7:32 PM", 492, 1), 238, 121),
  ],
  zh: [
    flight("YX2301", "云岫航空", leg("08:10", "11:25", 195, 0), leg("12:30", "15:20", 170, 0), 1580, 860),
    flight("NY6072", "南屿航空", leg("09:15", "15:40", 385, 1), leg("08:40", "14:30", 350, 1), 1090, 590),
    flight("LY1186", "鹿野航空", leg("11:40", "14:50", 190, 0), leg("16:05", "18:50", 165, 0), 1360, 720),
    flight("QC5530", "晴川航空", leg("07:05", "13:20", 375, 1), leg("10:20", "16:45", 385, 1), 1190, 640),
    flight("YX2317", "云岫航空", leg("15:20", "18:35", 195, 0), leg("19:40", "22:30", 170, 0), 1760, 980),
    flight("NY6090", "南屿航空", leg("17:30", "20:45", 195, 0), leg("07:15", "10:00", 165, 0), 1340, 705),
    flight("QC5548", "晴川航空", leg("20:55", "00:05", 190, 0), leg("21:10", "23:55", 165, 0), 1310, 690),
    flight("LY1198", "鹿野航空", leg("13:10", "19:30", 380, 1), leg("12:15", "18:20", 365, 1), 1240, 670),
  ],
};

const ROWS = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
const COLUMNS = ["A", "B", "C", "D", "E", "F"];
const TAKEN = ("10A 10B 10E 11C 11D 11F 12D 12F 13A 13B 13E 14B 14D 14F 15C 15E 15F 16A 16D 17B 17C 17F "
  + "18A 18E 18F 19B 19C 20A 20D 20E 21C 21F").split(" ");
