#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np


# In[3]:


import pandas as pd


# In[4]:


movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")


# In[5]:


movies.head()


# In[6]:


credits.head()


# In[7]:


credits.head()['crew']


# In[8]:


movies = movies.merge(credits,on='title')


# In[9]:


movies.head(1)


# In[10]:


# genres
# id
# keywords
# title
# overview
# cast
# crew
movies = movies[['movie_id','title','overview','genres','keywords','cast','crew']]


# In[11]:


movies['original_language'].value_counts()


# In[ ]:


movies.info()


# In[12]:


movies.head()


# In[13]:


movies.isnull().sum()


# In[14]:


movies.dropna(inplace=True)


# In[15]:


movies.duplicated().sum()


# In[16]:


movies.iloc[0].genres


# In[17]:


#'[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 14, "name": "Fantasy"}, {"id": 878, "name": "Science Fiction"}]'
#['Action','Adventure','Fantasy','Sci-Fi']


# In[18]:


def convert(obj):
    L = []
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L


# In[19]:


import ast
ast.literal_eval([{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 14, "name": "Fantasy"}, {"id": 878, "name": "Science Fiction"}])


# In[20]:


import ast

s = "[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}, {"id": 14, "name": "Fantasy"}, {"id": 878, "name": "Science Fiction"}]"
result = ast.literal_eval(s)


# In[21]:


import ast

s = "[{'id': 28, 'name': 'Action'}, {'id': 12, 'name': 'Adventure'}, {'id': 14, 'name': 'Fantasy'}, {'id': 878, 'name': 'Science Fiction'}]"
result = ast.literal_eval(s)


# In[22]:


def convert(obj):
    L = []
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L


# In[23]:


movies.head()


# In[24]:


movies['genres'] = movies['genres'].apply(convert)


# In[25]:


movies.head()


# In[26]:


movies['keywords'].apply(convert)


# In[27]:


movies['keywords'] = movies['keywords'].apply(convert)


# In[28]:


movies.head()


# In[29]:


def convert3(obj):
    L = []
    counter = 0
    for i in ast.literal_eval(obj):
        if counter != 3:
            L.append(i['name'])
            counter+=1
        else:
            break
    return L


# In[30]:


movies['cast'].apply(convert3)


# In[31]:


movies['cast'] = movies['cast'].apply(convert3)


# In[32]:


movies.head()


# In[33]:


def fetch_director(obj):
    L = []
    for i in ast.literal_eval(obj):
        if i['obj'] == 'Director':
            L.append(i['name'])
            break
    return L


# In[34]:


movies['crew'].apply(fetch_director)


# In[35]:


movies['overview'][0]


# In[36]:


movies['overview'].apply(lambda x:x.split())


# In[37]:


movies['overview'] = movies['overview'].apply(lambda x:x.split())


# In[38]:


movies.head()


# In[39]:


movies['crew'][0]


# In[40]:


import ast

def fetch_director(obj):
    for i in ast.literal_eval(obj):
        if i['job'] == 'Director':
            return i['name']
    return None


# In[41]:


movies['director'] = movies['crew'].apply(fetch_director)


# In[42]:


movies.head()


# In[43]:


movies['genres'].apply(lambda x:[i.replace(" ", "") for i in x])


# In[44]:


movies['genres'] = movies['genres'].apply(lambda x:[i.replace(" ", "") for i in x])


# In[45]:


movies.head()


# In[46]:


movies['keywords'] = movies['keywords'].apply(lambda x:[i.replace(" ", "") for i in x])
movies['cast'] = movies['cast'].apply(lambda x:[i.replace(" ", "") for i in x])


# In[47]:


movies['crew'] = movies['crew'].apply(lambda x:[i.replace(" ", "") for i in x])


# In[48]:


movies.head()


# In[49]:


movies.drop('crew', axis=1, inplace=True)


# In[50]:


movies.head()


# In[51]:


movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] 


# In[52]:


movies.head()


# In[53]:


new_df = movies[['movie_id','title','tags']]


# In[54]:


new_df


# In[55]:


new_df['tags'].apply(lambda x:" ".join(x))


# In[56]:


new_df['tags'] = new_df['tags'].apply(lambda x:" ".join(x))


# In[57]:


new_df.head()


# In[58]:


new_df['tags'][0]


# In[59]:


new_df['tags'].apply(lambda x:x.lower())


# In[60]:


new_df['tags'] = new_df['tags'].apply(lambda x:x.lower())


# In[61]:


new_df.head()


# In[62]:


get_ipython().system('pip install nltk')


# In[63]:


import nltk


# In[64]:


from nltk.stem.porter import PorterStemmer
ps = PorterStemmer()


# In[65]:


def stem(text):
    y = []
    
    for i in text.split():
        y.append(ps.stem(i))
        
    return " ".join(y)


# In[66]:


new_df['tags'] = new_df['tags'].apply(stem)


# In[67]:


new_df['tags'][0]


# In[68]:


import sklearn


# In[69]:


from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=5000,stop_words='english')


# In[70]:


cv.fit_transform(new_df['tags']).toarray()


# In[71]:


cv.fit_transform(new_df['tags']).toarray().shape


# In[72]:


vectors = cv.fit_transform(new_df['tags']).toarray()


# In[73]:


vectors


# In[74]:


vectors[0]


# In[75]:


feature_names = list(cv.get_feature_names_out())


# In[76]:


ps.stem('loving')


# In[77]:


stem('in the 22nd century, a paraplegic marine is dispatched to the moon pandora on a unique mission, but becomes torn between following orders and protecting an alien civilization. action adventure fantasy sciencefiction cultureclash future spacewar spacecolony society spacetravel futuristic romance space alien tribe alienplanet cgi marine soldier battle loveaffair antiwar powerrelations mindandsoul 3d samworthington zoesaldana sigourneyweaver')


# In[78]:


from sklearn.metrics.pairwise import cosine_similarity


# In[79]:


similarity = cosine_similarity(vectors)


# In[80]:


cosine_similarity(vectors).shape


# In[81]:


sorted(list(enumerate(similarity[0])),reverse=True,key=lambda x:x[1])[1:6]


# In[82]:


new_df[new_df['title'] == 'Batman Begins'].index[0]


# In[83]:


def recommend(movie):
    movie_index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]
    
    for i in movies_list:
        print(new_df.iloc[i[0]].title)


# In[84]:


recommend('Avatar')


# In[85]:


new_df.iloc[1214].title


# In[86]:


recommend('Batman Begins')


# In[87]:


recommend('Aliens')


# In[88]:


recommend('The Dark Knight Rises')


# In[89]:


import pickle


# In[90]:


pickle.dump(new_df,open('movies.pkl','wb'))


# In[91]:


new_df['title'].values


# In[92]:


new_df.to_dict()


# In[93]:


pickle.dump(new_df.to_dict(),open('movie_dict.pkl','wb'))


# In[94]:


pickle.dump(similarity,open('similarity.pkl','wb'))


# In[95]:


recommend('Avatar')


# In[96]:


recommend('Batman')


# In[ ]:




